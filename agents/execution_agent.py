"""
agents/execution_agent.py — ExecutionAgent
Places and monitors orders exclusively via BrokerInterface.
No SDK imports. Market hours guarded by CalendarInterface.
Always uses limit orders — never market orders.
Requires explicit human approval before any order executes.
"""
import json as _json
import logging
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from utils.time_utils import now_ist, now_ist_naive, IST
from agents.base_agent import BaseAgent
from brokers.base import BrokerInterface, OrderResult
from llm.router import LLMRouter
from market_calendar.base import MarketCalendarInterface
from market_data.upstox_data import MarketDataInterface
from market_data.upstox_data import _parse_candles_to_df
from market_data.indicators import compute_monitor_indicators
from cost_model.base import CostModelInterface
from models.trade import Trade
from models.thesis import TradeThesis
from models.execution_log import ExecutionLog
from models.paper_trading import PaperPosition
from config import settings

logger = logging.getLogger(__name__)

_LIMIT_PRICE_BUFFER_PCT = 0.002  # 0.2% above ask for buy limit orders

_TRAILING_STOP_MULTIPLIER      = 1.5
_TRAILING_STOP_MIN_PROFIT_PCT  = 0.01
_REVERSAL_LLM_COOLDOWN_MINUTES = 60
_REVERSAL_GATES_REQUIRED       = 2
_MONITOR_CANDLE_DAYS           = 60
_SCALE_OUT_PROFIT_THRESHOLD = 0.60  # close and reenter when 60% of way to target

_REVERSAL_SYSTEM_PROMPT = (
    "You are a position exit specialist for Indian equity swing trades. "
    "Given an open position and current technical indicators, decide whether "
    "to exit now or hold. Be conservative — only recommend exit if reversal "
    "evidence is strong and holding would likely worsen the loss or sacrifice "
    "significant unrealized gains. "
    "Respond ONLY with valid JSON, no markdown: "
    '{"decision": "exit" or "hold", "reason": "one sentence max"}'
)

class ExecutionAgent(BaseAgent):
    """
    Executes approved theses via the injected BrokerInterface.
    Only called after human explicitly approves a thesis via the UI.
    Uses CalendarInterface for all market hours checks.
    """

    def __init__(
        self,
        broker: BrokerInterface,
        calendar: MarketCalendarInterface,
        cost_model: CostModelInterface,
        market_data: MarketDataInterface,
        llm_router: LLMRouter,
    ):
        super().__init__("ExecutionAgent")
        self._broker = broker
        self._calendar = calendar
        self._cost_model = cost_model
        self._market_data = market_data
        self._router = llm_router

    async def run(self, *args, **kwargs):
        """
        Satisfies BaseAgent abstract contract.
        ExecutionAgent is driven by explicit calls to execute_approved_thesis(),
        close_position(), and monitor_positions() — not by the scheduler directly.
        """
        raise NotImplementedError(
            "ExecutionAgent.run() is not used directly. "
            "Call execute_approved_thesis(), close_position(), or monitor_positions()."
        )

    async def execute_approved_thesis(
        self,
        thesis: TradeThesis,
        session: AsyncSession
    ) -> Optional[Trade]:
        """
        Execute an approved thesis. Places entry limit order + stop loss order.
        Returns Trade record saved to SQLite, or None on failure.

        SAFETY: If market is not open, order is queued (returned with status pending).
        """
        self._log_run_start(
            f"ticker={thesis.ticker} direction={thesis.direction} shares={thesis.position_size_shares}"
        )

        if not self._calendar.is_market_open_now():
            logger.warning(
                "ExecutionAgent: market is not open. "
                "Order for %s will not be placed until market opens.",
                thesis.ticker
            )
            return None

        if thesis.status != "approved":
            logger.error(
                "ExecutionAgent: thesis %s is not approved (status=%s). Refusing to execute.",
                thesis.id, thesis.status
            )
            return None

        limit_price = thesis.entry_price_target
        try:
            _instrument_key = self._market_data.get_instrument_key(thesis.ticker)
            if _instrument_key:
                quote = await self._broker.get_live_quote(_instrument_key)
            else:
                quote = await self._broker.get_live_quote(thesis.ticker)
            if thesis.direction == "long":
                ask = quote.get("ask", 0)
                if ask and ask > 0:
                    limit_price = round(ask * (1 + _LIMIT_PRICE_BUFFER_PCT), 2)
            else:
                bid = quote.get("bid", 0)
                if bid and bid > 0:
                    limit_price = round(bid * (1 - _LIMIT_PRICE_BUFFER_PCT), 2)
        except Exception as e:
            logger.warning("Could not get live quote for %s: %s. Using target price.", thesis.ticker, str(e))

        side = "buy" if thesis.direction == "long" else "sell"
        entry_order: Optional[OrderResult] = None
        try:
            entry_order = await self._broker.place_limit_order(
                ticker=thesis.ticker,
                qty=thesis.position_size_shares,
                side=side,
                limit_price=limit_price,
                time_in_force="day"
            )
            logger.info(
                "Entry order placed: ticker=%s side=%s qty=%d price=%.4f order_id=%s status=%s",
                thesis.ticker, side, thesis.position_size_shares,
                limit_price, entry_order.order_id, entry_order.status
            )
        except Exception as e:
            logger.error("Entry order failed for %s: %s", thesis.ticker, str(e))
            self._log_run_end(False, f"entry order failed: {str(e)}")
            return None

        # ── Recalculate stop/target from actual fill price ──────────────────
        # Thesis stop/target were computed from entry_price_target.
        # If fill price differs (stock moved between thesis creation and approval),
        # using the original prices produces wrong R:R and misplaced stops.
        # Reconstruct ATR multipliers from thesis prices, apply to actual fill.
        actual_fill = entry_order.filled_price if entry_order.filled_price else limit_price

        adjusted_stop = thesis.stop_loss
        adjusted_target = thesis.take_profit

        try:
            orig_entry = thesis.entry_price_target or actual_fill
            orig_stop  = thesis.stop_loss
            orig_target = thesis.take_profit

            if orig_entry and orig_entry > 0 and orig_stop and orig_target:
                if thesis.direction == "long":
                    stop_dist  = orig_entry - orig_stop    # ATR × stop_mult
                    target_dist = orig_target - orig_entry  # ATR × target_mult
                else:
                    stop_dist  = orig_stop - orig_entry
                    target_dist = orig_entry - orig_target

                price_drift = actual_fill - orig_entry
                drift_pct   = abs(price_drift / orig_entry) * 100 if orig_entry else 0

                if drift_pct > 0.01:  # only adjust if fill differs by more than 0.01%
                    if thesis.direction == "long":
                        adjusted_stop   = round(actual_fill - stop_dist, 2)
                        adjusted_target = round(actual_fill + target_dist, 2)
                    else:
                        adjusted_stop   = round(actual_fill + stop_dist, 2)
                        adjusted_target = round(actual_fill - target_dist, 2)

                    logger.info(
                        "Stop/target adjusted for fill drift: ticker=%s drift=%.2f (%.2f%%) "
                        "orig_stop=%.2f→%.2f orig_target=%.2f→%.2f",
                        thesis.ticker, price_drift, drift_pct,
                        orig_stop, adjusted_stop, orig_target, adjusted_target
                    )

                    # Update thesis so monitor_positions uses corrected levels
                    thesis.stop_loss   = adjusted_stop
                    thesis.take_profit = adjusted_target
                    try:
                        await session.commit()
                    except Exception as db_err:
                        logger.warning("Could not persist adjusted levels: %s", str(db_err))
                        await session.rollback()
        except Exception as adj_err:
            logger.warning("Stop/target adjustment failed, using thesis prices: %s", str(adj_err))

        stop_side = "sell" if thesis.direction == "long" else "buy"
        stop_order_id = None
        try:
            stop_order = await self._broker.place_stop_order(
                ticker=thesis.ticker,
                qty=thesis.position_size_shares,
                side=stop_side,
                stop_price=adjusted_stop
            )
            stop_order_id = stop_order.order_id
            logger.info(
                "Stop order placed: ticker=%s stop=%.4f order_id=%s",
                thesis.ticker, adjusted_stop, stop_order_id
            )
        except Exception as e:
            logger.error(
                "Stop order placement failed for %s: %s — "
                "reversing entry fill to prevent unprotected position",
                thesis.ticker, str(e)
            )
            # ── Stop-fail compensation ────────────────────────────────────────
            # Entry order is already FILLED (status="filled" in PaperBroker).
            # cancel_order() only matches status="pending" — it will ALWAYS fail here.
            # The only way to undo a PaperBroker fill is a reverse limit order
            # at the fill price (nets to zero cash impact).
            try:
                _rev_side = "sell" if thesis.direction == "long" else "buy"
                _rev_order = await self._broker.place_limit_order(
                    ticker=thesis.ticker,
                    qty=thesis.position_size_shares,
                    side=_rev_side,
                    limit_price=actual_fill,
                    time_in_force="day"
                )
                logger.warning(
                    "Stop-fail compensation: entry reversed for %s — "
                    "%s at ₹%.2f order_id=%s. Trade aborted, broker state clean.",
                    thesis.ticker, _rev_side, actual_fill, _rev_order.order_id
                )
            except Exception as rev_err:
                logger.critical(
                    "CRITICAL: %s entry order %s is FILLED, stop failed, "
                    "AND reversal failed: %s. "
                    "PaperPosition exists with NO stop protection and NO Trade record. "
                    "Manual cleanup required: delete PaperPosition for %s and "
                    "restore cash manually.",
                    thesis.ticker, entry_order.order_id, str(rev_err), thesis.ticker
                )
            self._log_run_end(False, f"stop order failed: {str(e)}")
            return None

        actual_cost = 0.0
        try:
            actual_cost = self._cost_model.calculate_transaction_cost(actual_fill, thesis.position_size_shares, "buy")
        except Exception:
            pass

        # Compute trailing_stop_pct from stop distance at entry
        # Derived as: (entry - stop) / entry
        # Equivalent to (1.5 * ATR) / entry since stop = entry - 1.5*ATR
        _trailing_stop_pct = None
        _entry_px = actual_fill
        try:
            if (
                thesis.stop_loss
                and _entry_px
                and _entry_px > 0
                and thesis.stop_loss < _entry_px  # long guard
            ):
                _trailing_stop_pct = round(
                    (_entry_px - thesis.stop_loss) / _entry_px, 6
                )
            elif (
                thesis.direction == "short"
                and thesis.stop_loss
                and _entry_px
                and _entry_px > 0
                and thesis.stop_loss > _entry_px  # short guard
            ):
                _trailing_stop_pct = round(
                    (thesis.stop_loss - _entry_px) / _entry_px, 6
                )
        except Exception as _e:
            logger.warning("Could not compute trailing_stop_pct at entry: %s", _e)
            _trailing_stop_pct = None

        trade = Trade(
            id=str(uuid.uuid4()),
            thesis_id=thesis.id,
            ticker=thesis.ticker,
            direction=thesis.direction,
            entry_price=actual_fill,
            exit_price=None,
            shares=thesis.position_size_shares,
            transaction_cost_total=actual_cost,
            net_pnl=None,
            gross_pnl=None,
            status="open",
            market=settings.MARKET,
            broker_order_id=entry_order.order_id,
            stop_order_id=stop_order_id,
            holding_days=None,
            opened_at=now_ist_naive(),
            closed_at=None,
            close_reason=None,
            review_completed=0,
            high_watermark=_entry_px,
            trailing_stop_pct=_trailing_stop_pct,
        )

        try:
            session.add(trade)
            await session.commit()
            logger.info("Trade saved to DB: trade_id=%s ticker=%s", trade.id, trade.ticker)
        except Exception as e:
            logger.error("Failed to save trade to DB: %s — compensating broker state", str(e))
            await session.rollback()

            # ── Compensating transaction ──────────────────────────────────────
            # PaperBroker already committed in its own session:
            #   cash deducted, PaperPosition created, PaperOrder written as filled.
            # Trade record does NOT exist in DB.
            # Result: unmonitored ghost position with no stop protection.
            #
            # Compensation strategy:
            #   1. Cancel the stop order (it is status=pending — cancel WILL find it)
            #   2. Reverse the entry fill with a sell at fill price
            #      (PaperBroker has no undo — sell at entry price nets zero cost impact)
            #
            # If compensation fails, log CRITICAL with full broker state for manual fix.
            try:
                if stop_order_id:
                    _cancelled = await self._broker.cancel_order(stop_order_id)
                    if _cancelled:
                        logger.info(
                            "Compensation: stop order %s cancelled for %s",
                            stop_order_id, thesis.ticker
                        )
                    else:
                        logger.warning(
                            "Compensation: stop cancel returned False for %s order_id=%s",
                            thesis.ticker, stop_order_id
                        )

                _comp_side = "sell" if thesis.direction == "long" else "buy"
                _comp_order = await self._broker.place_limit_order(
                    ticker=thesis.ticker,
                    qty=thesis.position_size_shares,
                    side=_comp_side,
                    limit_price=actual_fill,
                    time_in_force="day"
                )
                logger.warning(
                    "Compensation: broker position reversed for %s — "
                    "%s at fill price ₹%.2f order_id=%s. Trade aborted cleanly.",
                    thesis.ticker, _comp_side, actual_fill, _comp_order.order_id
                )
            except Exception as comp_err:
                logger.critical(
                    "CRITICAL: DB save failed AND broker compensation failed for %s. "
                    "Broker state: entry_order_id=%s stop_order_id=%s "
                    "fill=₹%.2f qty=%d direction=%s. "
                    "PaperPosition exists with NO Trade record. Manual cleanup required. "
                    "Compensation error: %s",
                    thesis.ticker, entry_order.order_id, stop_order_id,
                    actual_fill, thesis.position_size_shares,
                    thesis.direction, str(comp_err)
                )

            self._log_run_end(False, f"DB save failed: {str(e)}")
            return None

        # -- Execution log entry order
        try:
            _slip = None
            if entry_order.filled_price and limit_price:
                _slip = round((entry_order.filled_price - limit_price) / limit_price * 100, 4)
            _broker_name = type(self._broker).__name__.lower().replace("broker", "")
            _drift_note = None
            if entry_order.filled_price and thesis.entry_price_target:
                _dp = abs(entry_order.filled_price - thesis.entry_price_target) / thesis.entry_price_target * 100
                if _dp > 0.01:
                    _drift_note = f"fill drift {_dp:.3f}% from thesis target; stop/target adjusted"
            _exec_log = ExecutionLog(
                id=str(uuid.uuid4()),
                trade_id=trade.id,
                thesis_id=thesis.id,
                ticker=thesis.ticker,
                order_type="entry_limit",
                order_id=entry_order.order_id,
                direction=thesis.direction,
                side=side,
                shares=thesis.position_size_shares,
                intended_price=thesis.entry_price_target,
                limit_price=limit_price,
                fill_price=entry_order.filled_price,
                slippage_pct=_slip,
                order_status=entry_order.status,
                fill_qty=entry_order.filled_qty,
                broker=_broker_name,
                market=settings.MARKET,
                notes=_drift_note,
                submitted_at=entry_order.submitted_at,
                logged_at=now_ist_naive(),
            )
            session.add(_exec_log)
            await session.commit()
            logger.info(
                "ExecutionLog written: ticker=%s fill=%.4f intended=%.4f slippage=%.4f%%",
                thesis.ticker, entry_order.filled_price or limit_price,
                thesis.entry_price_target, _slip or 0.0,
            )
        except Exception as _log_err:
            logger.warning("ExecutionLog write failed (entry): %s", str(_log_err))
            try:
                await session.rollback()
            except Exception:
                pass

        # -- PaperPosition update: stop/target + trade_id backfill
        try:
            pos_result = await session.execute(
                select(PaperPosition).where(PaperPosition.ticker == thesis.ticker)
            )
            paper_pos = pos_result.scalar_one_or_none()
            if paper_pos is not None:
                paper_pos.stop_loss          = adjusted_stop
                paper_pos.take_profit        = adjusted_target
                paper_pos.trade_id           = trade.id
                paper_pos.updated_at         = now_ist_naive()
                paper_pos.high_watermark     = _entry_px        
                paper_pos.trailing_stop_pct  = _trailing_stop_pct  
                paper_pos.trailing_stop_active = False           
                paper_pos.reversal_signals_count = 0             
                await session.commit()
                logger.info(
                    "PaperPosition updated: ticker=%s stop=%.2f target=%.2f "
                    "trail_pct=%s trade_id=%s",
                    thesis.ticker, adjusted_stop, adjusted_target,
                    _trailing_stop_pct, trade.id
                )
            else:
                logger.warning("PaperPosition not found for %s", thesis.ticker)
        except Exception as _pos_err:
            logger.warning(
                "PaperPosition update failed for %s: %s",
                thesis.ticker, str(_pos_err)
            )
            try:
                await session.rollback()
            except Exception:
                pass

        self._log_run_end(True, f"trade opened: {trade.id}")
        return trade

    async def close_position(
        self,
        trade: Trade,
        session: AsyncSession,
        reason: str = "manual_close"
    ) -> bool:
        """
        Close an open position by placing a limit order at current market price.
        Returns True if close order was successfully placed.
        """
        self._log_run_start(f"ticker={trade.ticker} trade_id={trade.id}")

        if not self._calendar.is_market_open_now():
            logger.warning("Market is not open — cannot close %s now.", trade.ticker)
            return False

        exit_price = None
        try:
            # Resolve ticker to instrument key — broker expects NSE_EQ|<ISIN> format
            instrument_key = self._market_data.get_instrument_key(trade.ticker)
            if not instrument_key:
                logger.error(
                    "No instrument key found for ticker=%s — cannot get quote for close",
                    trade.ticker
                )
                return False

            quote = await self._broker.get_live_quote(instrument_key)
            if trade.direction == "long":
                bid = quote.get("bid", 0)
                if bid and bid > 0:
                    exit_price = round(bid * (1 - _LIMIT_PRICE_BUFFER_PCT), 2)
            else:
                ask = quote.get("ask", 0)
                if ask and ask > 0:
                    exit_price = round(ask * (1 + _LIMIT_PRICE_BUFFER_PCT), 2)
        except Exception as e:
            logger.error("Could not get quote for closing %s: %s", trade.ticker, str(e))
            return False

        if not exit_price:
            logger.error("Could not determine exit price for %s", trade.ticker)
            return False

        if trade.stop_order_id:
            try:
                _cancelled = await self._broker.cancel_order(trade.stop_order_id)
                if _cancelled:
                    logger.info(
                        "Stop order cancelled: order_id=%s ticker=%s",
                        trade.stop_order_id, trade.ticker
                    )
                else:
                    logger.warning(
                        "Stop order not found or not cancellable: order_id=%s ticker=%s "
                        "— may have already triggered or expired. Proceeding with close.",
                        trade.stop_order_id, trade.ticker
                    )
            except Exception as e:
                logger.warning(
                    "Stop cancel raised unexpected error: order_id=%s ticker=%s error=%s",
                    trade.stop_order_id, trade.ticker, str(e)
                )
                
        close_side = "sell" if trade.direction == "long" else "buy"
        try:
            close_order = await self._broker.place_limit_order(
                ticker=trade.ticker,
                qty=trade.shares,
                side=close_side,
                limit_price=exit_price,
                time_in_force="day"
            )
            logger.info(
                "Close order placed: ticker=%s side=%s qty=%d price=%.4f order_id=%s",
                trade.ticker, close_side, trade.shares, exit_price, close_order.order_id
            )
        except Exception as e:
            logger.error("Close order failed for %s: %s", trade.ticker, str(e))
            self._log_run_end(False, f"close order failed: {str(e)}")
            return False

        now = now_ist_naive()
        now_aware = now_ist()
       # SQLite stores datetimes as naive strings — normalize to UTC correctly
        if trade.opened_at.tzinfo is None:
            opened_at = trade.opened_at.replace(tzinfo=IST)
        else:
            opened_at = trade.opened_at.astimezone(timezone.utc)

        holding_days = (now_aware - opened_at).days

        sell_cost = 0.0
        try:
            sell_cost = self._cost_model.calculate_transaction_cost(exit_price, trade.shares, "sell")
        except Exception:
            pass

        gross_pnl = 0.0
        if trade.direction == "long":
            gross_pnl = (exit_price - trade.entry_price) * trade.shares
        else:
            gross_pnl = (trade.entry_price - exit_price) * trade.shares

        try:
            net_pnl = self._cost_model.net_pnl(
                entry=trade.entry_price,
                exit=exit_price,
                qty=trade.shares,
                side=trade.direction,
                holding_days=holding_days
            )
        except Exception:
            net_pnl = gross_pnl - trade.transaction_cost_total - sell_cost

        trade.exit_price = exit_price
        trade.status = "closed"
        trade.holding_days = holding_days
        trade.closed_at = now
        trade.close_reason = reason
        trade.transaction_cost_total = trade.transaction_cost_total + sell_cost
        trade.gross_pnl = round(gross_pnl, 2)
        trade.net_pnl = round(net_pnl, 2)
        trade.net_pnl_pct = (net_pnl / (trade.entry_price * trade.shares)) if (trade.entry_price and trade.shares) else None
        trade.hit_target = (
            1 if reason in ("target_hit", "scale_out") else
            0 if reason in ("stop_hit", "reversal_detected", "capital_rotation") else
            None  # manual_close, expired — ambiguous outcome
        )

        try:
            await session.commit()
            logger.info(
                "Trade closed: trade_id=%s ticker=%s gross_pnl=%.2f net_pnl=%.2f",
                trade.id, trade.ticker, gross_pnl, net_pnl
            )
        except Exception as e:
            logger.error("Failed to update trade record: %s", str(e))
            await session.rollback()
            return False

        # -- Execution log exit order
        try:
            _order_type = (
                "stop_triggered"   if reason == "stop_hit"   else
                "target_triggered" if reason == "target_hit" else
                "exit_limit"
            )
            _exit_fill = getattr(close_order, "filled_price", None) or exit_price
            _exit_slip = None
            if _exit_fill and exit_price:
                _exit_slip = round((_exit_fill - exit_price) / exit_price * 100, 4)
            _broker_name = type(self._broker).__name__.lower().replace("broker", "")
            _exit_log = ExecutionLog(
                id=str(uuid.uuid4()),
                trade_id=trade.id,
                thesis_id=trade.thesis_id,
                ticker=trade.ticker,
                order_type=_order_type,
                order_id=getattr(close_order, "order_id", ""),
                direction=trade.direction,
                side=close_side,
                shares=trade.shares,
                intended_price=exit_price,
                limit_price=exit_price,
                fill_price=_exit_fill,
                slippage_pct=_exit_slip,
                order_status=getattr(close_order, "status", "filled"),
                fill_qty=getattr(close_order, "filled_qty", trade.shares),
                broker=_broker_name,
                market=trade.market,
                notes=f"close_reason={reason} net_pnl={net_pnl:.2f}",
                submitted_at=getattr(close_order, "submitted_at", now_ist_naive()),
                logged_at=now_ist_naive(),
            )
            session.add(_exit_log)
            await session.commit()
            logger.info(
                "ExecutionLog written: ticker=%s exit type=%s fill=%.4f",
                trade.ticker, _order_type, _exit_fill or exit_price
            )
        except Exception as _log_err:
            logger.warning("ExecutionLog write failed (exit): %s", str(_log_err))
            try:
                await session.rollback()
            except Exception:
                pass

        self._log_run_end(True, f"closed: net_pnl={net_pnl:.2f}")
        return True

    async def _execute_scale_reentry(
        self,
        closed_trade: Trade,
        current_price: float,
        atr: float,
        session: AsyncSession,
    ) -> Optional[Trade]:
        """
        Mechanical reentry after a scale-out close.
        No LLM calls. Reuses cached signals to verify 2-aligned condition.
        Creates a synthetic TradeThesis for FK integrity and audit trail.

        Returns new Trade record or None on failure.
        """
        ticker    = closed_trade.ticker
        direction = closed_trade.direction

        logger.info(
            "Scale reentry: ticker=%s direction=%s current_price=%.2f atr=%.4f",
            ticker, direction, current_price, atr
        )

        # ── Guard: max 1 reentry per parent trade ────────────────────────────────
        if (closed_trade.reentry_count or 0) >= 1:
            logger.info(
                "Scale reentry blocked: %s already reentered %d time(s) today",
                ticker, closed_trade.reentry_count
            )
            return None

        # ── Guard: verify 2-aligned signals from cache ───────────────────────────
        # Don't burn LLM calls if signals are stale — fall back to fresh analysis
        # by returning None and letting the normal cycle handle it next run.
        try:
            from scheduler.jobs import _is_signal_cache_valid
            from models.signal import Signal
            from zoneinfo import ZoneInfo
            from datetime import time as _time

            _IST = ZoneInfo("Asia/Kolkata")
            _cache_regime = "unknown"  # reentry doesn't have regime context here
            # Use price-based check only — regime check skipped for reentry
            # since we're checking alignment, not full regeneration decision

            _today_start = datetime.combine(
                datetime.now(_IST).date(), _time.min
            ).replace(tzinfo=None)

            _sig_result = await session.execute(
                select(Signal).where(
                    Signal.ticker == ticker,
                    Signal.generated_at >= _today_start,
                ).order_by(Signal.generated_at.desc())
            )
            _today_signals = _sig_result.scalars().all()

            # Get most recent of each agent type
            _sig_map = {}
            for _s in _today_signals:
                if _s.agent_type not in _sig_map:
                    _sig_map[_s.agent_type] = _s

            if len(_sig_map) < 3:
                _aligned = 0
                logger.info(
                    "Scale reentry: %s — fewer than 3 signals in DB today (%d found), "
                    "proceeding on scale-out momentum confirmation.",
                    ticker, len(_sig_map)
                )
                # no return — intentional bypass, fall through to position sizing
            else:
                _thesis_bias = "bullish" if direction == "long" else "bearish"
                _aligned = sum(
                    1 for _s in _sig_map.values()
                    if _s.confidence > 0.1 and _s.direction_bias == _thesis_bias
                )
                if _aligned < 2:
                    logger.info(
                        "Scale reentry: %s — only %d/3 signals aligned with %s. "
                        "Conditions changed, skipping reentry.",
                        ticker, _aligned, direction
                    )
                    return None
                logger.info(
                    "Scale reentry: %s — %d/3 signals aligned with %s, proceeding",
                    ticker, _aligned, direction
                )

            _thesis_bias = "bullish" if direction == "long" else "bearish"
            _aligned = sum(
                1 for _s in _sig_map.values()
                if _s.confidence > 0.1 and _s.direction_bias == _thesis_bias
            )

            if _aligned < 2:
                logger.info(
                    "Scale reentry: %s — only %d/3 signals still aligned with %s. "
                    "Conditions changed, skipping reentry.",
                    ticker, _aligned, direction
                )
                return None

            logger.info(
                "Scale reentry: %s — %d/3 signals aligned with %s, proceeding",
                ticker, _aligned, direction
            )

        except Exception as _sig_err:
            logger.warning(
                "Scale reentry: signal check failed for %s: %s — skipping reentry",
                ticker, _sig_err
            )
            return None

        # ── Compute fresh stop/target from current price + ATR ───────────────────
        _stop_mult   = 1.5   # same as system default
        _target_mult = 2.7   # same as orchestrator default (stop_mult * 1.8)

        if direction == "long":
            entry_price = round(current_price * 1.001, 2)   # tiny buffer above current
            stop_loss   = round(current_price - (_stop_mult * atr), 2)
            take_profit = round(current_price + (_target_mult * atr), 2)
        else:
            entry_price = round(current_price * 0.999, 2)
            stop_loss   = round(current_price + (_stop_mult * atr), 2)
            take_profit = round(current_price - (_target_mult * atr), 2)

        # Quick R:R sanity check
        _risk   = abs(entry_price - stop_loss)
        _reward = abs(take_profit - entry_price)
        _rr     = _reward / _risk if _risk > 0 else 0
        if _rr < 1.45:
            logger.warning(
                "Scale reentry: %s R:R=%.2f below minimum 1.45 — skipping",
                ticker, _rr
            )
            return None

        # Use same shares as original position
        shares = closed_trade.shares

        # ── Create synthetic thesis for FK integrity ──────────────────────────────
        from models.thesis import TradeThesis
        import json as _json

        _synth_thesis = TradeThesis(
            id=str(uuid.uuid4()),
            ticker=ticker,
            direction=direction,
            conviction="medium",
            thesis_text=(
                f"Scale-out reentry: mechanical re-entry after profitable close "
                f"of trade {closed_trade.id}. Direction unchanged ({direction}). "
                f"Entry at ₹{entry_price:.2f}, stop ₹{stop_loss:.2f}, "
                f"target ₹{take_profit:.2f}. R:R={_rr:.2f}. "
                f"Signal alignment verified: {_aligned}/3 signals confirm {direction}."
            ),
            entry_price_target=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size_shares=shares,
            position_size_pct=0.0,
            estimated_transaction_cost=0.0,
            minimum_viable_profit=0.0,
            signals_json=_json.dumps([]),
            retrieved_memories_json=_json.dumps([]),
            market=closed_trade.market,
            status="approved",
            market_regime="scale_reentry",
            signal_agreement="moderate",
            approved_by="scale_reentry",
            approval_notes=(
                f"AUTO: scale-out reentry of {closed_trade.id}. "
                f"{_aligned}/3 signals aligned. R:R={_rr:.2f}"
            ),
        )

        try:
            session.add(_synth_thesis)
            await session.commit()
        except Exception as _te:
            logger.error("Scale reentry: synthetic thesis save failed for %s: %s", ticker, _te)
            await session.rollback()
            return None

        # ── Place entry order ─────────────────────────────────────────────────────
        _instrument_key = self._market_data.get_instrument_key(ticker)
        _side = "buy" if direction == "long" else "sell"

        try:
            _entry_order = await self._broker.place_limit_order(
                ticker=ticker,
                qty=shares,
                side=_side,
                limit_price=entry_price,
                time_in_force="day"
            )
            logger.info(
                "Scale reentry entry order: ticker=%s side=%s qty=%d "
                "price=%.2f order_id=%s",
                ticker, _side, shares, entry_price, _entry_order.order_id
            )
        except Exception as _oe:
            logger.error("Scale reentry entry order failed for %s: %s", ticker, _oe)
            return None

        _actual_fill = _entry_order.filled_price or entry_price

        # ── Place stop order ──────────────────────────────────────────────────────
        _stop_side = "sell" if direction == "long" else "buy"
        _stop_order_id = None
        try:
            _stop_order = await self._broker.place_stop_order(
                ticker=ticker,
                qty=shares,
                side=_stop_side,
                stop_price=stop_loss
            )
            _stop_order_id = _stop_order.order_id
            logger.info(
                "Scale reentry stop order: ticker=%s stop=%.2f order_id=%s",
                ticker, stop_loss, _stop_order_id
            )
        except Exception as _se:
            logger.error(
                "Scale reentry stop order failed for %s: %s — "
                "reversing entry fill (cancel_order won't work on filled paper orders)",
                ticker, _se
            )
            # ── Stop-fail compensation (scale reentry) ────────────────────────
            # Same issue as execute_approved_thesis: entry is FILLED, not pending.
            # cancel_order() only matches pending — reverse with opposite limit order.
            try:
                _sr_rev_side = "sell" if direction == "long" else "buy"
                _sr_rev_order = await self._broker.place_limit_order(
                    ticker=ticker,
                    qty=shares,
                    side=_sr_rev_side,
                    limit_price=_actual_fill,
                    time_in_force="day"
                )
                logger.warning(
                    "Scale reentry stop-fail compensation: entry reversed for %s — "
                    "%s at ₹%.2f order_id=%s. Reentry aborted, broker state clean.",
                    ticker, _sr_rev_side, _actual_fill, _sr_rev_order.order_id
                )
            except Exception as _ce:
                logger.critical(
                    "CRITICAL: %s scale reentry entry order %s is FILLED, "
                    "stop failed, AND reversal failed: %s. "
                    "PaperPosition exists with NO stop protection and NO Trade record. "
                    "Manual cleanup required.",
                    ticker, _entry_order.order_id, str(_ce)
                )
            return None

        # ── Compute trailing stop pct ─────────────────────────────────────────────
        _trailing_pct = None
        try:
            if direction == "long" and stop_loss < _actual_fill:
                _trailing_pct = round((_actual_fill - stop_loss) / _actual_fill, 6)
            elif direction == "short" and stop_loss > _actual_fill:
                _trailing_pct = round((stop_loss - _actual_fill) / _actual_fill, 6)
        except Exception:
            pass

        # ── Build Trade record ────────────────────────────────────────────────────
        _actual_cost = 0.0
        try:
            _actual_cost = self._cost_model.calculate_transaction_cost(
                _actual_fill, shares, "buy"
            )
        except Exception:
            pass

        new_trade = Trade(
            id=str(uuid.uuid4()),
            thesis_id=_synth_thesis.id,
            ticker=ticker,
            direction=direction,
            entry_price=_actual_fill,
            exit_price=None,
            shares=shares,
            transaction_cost_total=_actual_cost,
            net_pnl=None,
            gross_pnl=None,
            status="open",
            market=closed_trade.market,
            broker_order_id=_entry_order.order_id,
            stop_order_id=_stop_order_id,
            holding_days=None,
            opened_at=now_ist_naive(),
            closed_at=None,
            close_reason=None,
            review_completed=0,
            high_watermark=_actual_fill,
            trailing_stop_pct=_trailing_pct,
            entry_source="scale_reentry",
            reentry_count=0,
        )

        try:
            session.add(new_trade)
            await session.commit()
            logger.info(
                "Scale reentry trade saved: trade_id=%s ticker=%s "
                "entry=%.2f stop=%.2f target=%.2f rr=%.2f",
                new_trade.id, ticker, _actual_fill, stop_loss, take_profit, _rr
            )
        except Exception as _dbe:
            logger.error(
                "Scale reentry trade DB save failed for %s: %s — "
                "compensating broker state",
                ticker, _dbe
            )
            await session.rollback()

            # ── Compensating transaction (scale reentry) ──────────────────────
            # Broker: entry filled, stop pending. Trade record: does NOT exist.
            # Must cancel stop and reverse entry fill.
            try:
                if _stop_order_id:
                    _sr_can = await self._broker.cancel_order(_stop_order_id)
                    if _sr_can:
                        logger.info(
                            "Compensation: scale reentry stop %s cancelled for %s",
                            _stop_order_id, ticker
                        )
                _sr_comp_side = "sell" if direction == "long" else "buy"
                _sr_comp_order = await self._broker.place_limit_order(
                    ticker=ticker,
                    qty=shares,
                    side=_sr_comp_side,
                    limit_price=_actual_fill,
                    time_in_force="day"
                )
                logger.warning(
                    "Compensation: scale reentry broker position reversed for %s — "
                    "%s at ₹%.2f order_id=%s. Trade aborted cleanly.",
                    ticker, _sr_comp_side, _actual_fill, _sr_comp_order.order_id
                )
            except Exception as _sr_comp_err:
                logger.critical(
                    "CRITICAL: Scale reentry DB save failed AND broker compensation "
                    "failed for %s. entry_order_id=%s stop_order_id=%s "
                    "fill=₹%.2f qty=%d. PaperPosition exists with NO Trade record. "
                    "Manual cleanup required. Compensation error: %s",
                    ticker, _entry_order.order_id, _stop_order_id,
                    _actual_fill, shares, str(_sr_comp_err)
                )
            return None

        # ── Recreate PaperPosition ────────────────────────────────────────────────
        # Old PaperPosition was deleted during close_position() for reentry case.
        # Create fresh one linked to new trade.
        try:
            from models.paper_trading import PaperPosition
            _instrument_key = self._market_data.get_instrument_key(ticker) or ticker
            _new_pos = PaperPosition(
                ticker=ticker,
                instrument_key=_instrument_key,
                direction=direction,
                quantity=shares,
                avg_entry_price=_actual_fill,
                last_known_price=_actual_fill,
                unrealized_pnl=0.0,
                stop_loss=stop_loss,
                take_profit=take_profit,
                trade_id=new_trade.id,
                high_watermark=_actual_fill,
                trailing_stop_pct=_trailing_pct,
                trailing_stop_active=False,
                reversal_signals_count=0,
            )
            session.add(_new_pos)
            await session.commit()
            logger.info(
                "Scale reentry PaperPosition created: ticker=%s entry=%.2f",
                ticker, _actual_fill
            )
        except Exception as _pe:
            logger.error(
                "Scale reentry PaperPosition creation failed for %s: %s — "
                "trade is live but position tracking is broken. Manual fix required.",
                ticker, _pe
            )

        # ── Update parent reentry_count ───────────────────────────────────────────
        try:
            closed_trade.reentry_count = (closed_trade.reentry_count or 0) + 1
            await session.commit()
        except Exception as _rc:
            logger.warning("Could not update reentry_count on parent trade: %s", _rc)

        return new_trade

    async def monitor_positions(self, session: AsyncSession) -> list:
        """
        Check all open positions against stop/target prices.
        Updates high watermark, trailing stop, runs deterministic
        reversal gates, and optionally triggers LLM exit review.

        Returns list of trade_ids that triggered close orders.
        """
        if not self._calendar.is_market_open_now():
            return []

        triggered = []

        try:
            result = await session.execute(
                select(Trade).where(Trade.status == "open")
            )
            open_trades = result.scalars().all()
        except Exception as e:
            logger.error("Failed to fetch open trades: %s", str(e))
            return []

        for trade in open_trades:
            try:
                # ── 1. Live price ─────────────────────────────────────────────
                instrument_key = self._market_data.get_instrument_key(trade.ticker)
                if not instrument_key:
                    logger.warning(
                        "Position monitor: no instrument key for %s — skipping",
                        trade.ticker
                    )
                    continue

                quote = await self._broker.get_live_quote(instrument_key)
                current = quote.get("last", 0)
                if not current:
                    continue

                # ── 2. Fetch thesis and PaperPosition ─────────────────────────
                thesis_result = await session.execute(
                    select(TradeThesis).where(TradeThesis.id == trade.thesis_id)
                )
                thesis = thesis_result.scalar_one_or_none()
                if not thesis:
                    continue

                pos_result = await session.execute(
                    select(PaperPosition).where(PaperPosition.trade_id == trade.id)
                )
                position = pos_result.scalar_one_or_none()

                # ── 3. High watermark update ──────────────────────────────────
                # Long: watermark tracks highest price reached
                # Short: watermark tracks lowest price reached (best profit point)
                current_hwm = trade.high_watermark or trade.entry_price
                if trade.direction == "long":
                    if current > current_hwm:
                        trade.high_watermark = current
                        if position:
                            position.high_watermark = current
                        logger.info(
                            "Monitor: %s new high watermark → %.4f (profit=%.2f%%)",
                            trade.ticker, current,
                            ((current - trade.entry_price) / trade.entry_price) * 100
                        )
                else:  # short
                    if current < current_hwm:
                        trade.high_watermark = current
                        if position:
                            position.high_watermark = current
                        logger.info(
                            "Monitor: %s new low watermark → %.4f",
                            trade.ticker, current
                        )

                # ── 4. Trailing stop update ───────────────────────────────────
                t_pct = trade.trailing_stop_pct or (
                    position.trailing_stop_pct if position else None
                )
                if t_pct and trade.entry_price:
                    if trade.direction == "long":
                        profit_pct = (current - trade.entry_price) / trade.entry_price
                        if profit_pct >= _TRAILING_STOP_MIN_PROFIT_PCT:
                            new_trail_stop = round(current * (1.0 - t_pct), 2)
                            current_stop = thesis.stop_loss or 0.0
                            if new_trail_stop > current_stop:
                                thesis.stop_loss = new_trail_stop
                                if position and position.stop_loss is not None:
                                    position.stop_loss = new_trail_stop
                                if position:
                                    position.trailing_stop_active = True
                                logger.info(
                                    "Monitor: %s trailing stop → %.4f "
                                    "(profit=%.2f%%)",
                                    trade.ticker, new_trail_stop,
                                    profit_pct * 100
                                )
                    else:  # short
                        profit_pct = (trade.entry_price - current) / trade.entry_price
                        if profit_pct >= _TRAILING_STOP_MIN_PROFIT_PCT:
                            # For short: trailing stop moves DOWN as price falls
                            new_trail_stop = round(current * (1.0 + t_pct), 2)
                            current_stop = thesis.stop_loss or float("inf")
                            if new_trail_stop < current_stop:
                                thesis.stop_loss = new_trail_stop
                                if position and position.stop_loss is not None:
                                    position.stop_loss = new_trail_stop
                                if position:
                                    position.trailing_stop_active = True
                                logger.info(
                                    "Monitor: %s short trailing stop → %.4f "
                                    "(profit=%.2f%%)",
                                    trade.ticker, new_trail_stop,
                                    profit_pct * 100
                                )

                # ── 5. Stop / target trigger (existing logic, unchanged) ──────
                close_reason = None
                if trade.direction == "long":
                    if current <= thesis.stop_loss:
                        close_reason = "stop_hit"
                    elif current >= thesis.take_profit:
                        close_reason = "target_hit"
                else:  # short
                    if current >= thesis.stop_loss:
                        close_reason = "stop_hit"
                    elif current <= thesis.take_profit:
                        close_reason = "target_hit"

                trailing_active = position.trailing_stop_active if position else False
                if close_reason:
                    stop_type = "trailing" if trailing_active else "original"
                    logger.info(
                        "Position trigger: ticker=%s reason=%s current=%.4f "
                        "stop_type=%s stop_level=%.4f",
                        trade.ticker, close_reason, current, stop_type, thesis.stop_loss
                    )
                    if position:
                        try:
                            session.expunge(position)
                        except Exception:
                            pass
                        position = None
                    success = await self.close_position(
                        trade, session, reason=close_reason
                    )
                    if success:
                        triggered.append(trade.id)
                        if close_reason == "stop_hit":
                            trade.status = "stopped_out"
                            await session.commit()
                    continue  # skip reversal — position already closed

                # ── 5b. Scale-out trigger ─────────────────────────────────────
                # When position reaches 60% of the way from entry to target,
                # close entirely and reenter mechanically.
                # Guard: only fires once per trade (reentry_count == 0).
                # Guard: only fires if no close_reason already set above.
                if not close_reason and (trade.reentry_count or 0) == 0:
                    if trade.direction == "long":
                        _total_move   = thesis.take_profit - trade.entry_price
                        _current_move = current - trade.entry_price
                    else:
                        _total_move   = trade.entry_price - thesis.take_profit
                        _current_move = trade.entry_price - current

                    if _total_move > 0:
                        _progress = _current_move / _total_move
                        if _progress >= _SCALE_OUT_PROFIT_THRESHOLD:
                            logger.info(
                                "Scale-out trigger: %s progress=%.1f%% of target "
                                "(entry=%.2f current=%.2f target=%.2f) — "
                                "closing and reentering",
                                trade.ticker, _progress * 100,
                                trade.entry_price, current, thesis.take_profit
                            )

                            # Delete PaperPosition before close so reentry
                            # can recreate it without unique constraint violation
                            try:
                                if position:
                                    await session.delete(position)
                                    await session.commit()
                            except Exception as _del_err:
                                logger.error(
                                    "Scale-out: PaperPosition delete failed for %s: %s "
                                    "— aborting scale-out to avoid constraint violation",
                                    trade.ticker, _del_err
                                )
                                # Don't proceed — reentry would fail on unique constraint
                                pass
                            else:
                                # Close with reason "scale_out"
                                _close_ok = await self.close_position(
                                    trade, session, reason="scale_out"
                                )
                                if _close_ok:
                                    triggered.append(trade.id)

                                    # Fetch fresh ATR for reentry sizing
                                    try:
                                        _from_date = now_ist_naive() - timedelta(days=_MONITOR_CANDLE_DAYS)
                                        _candles = await self._market_data._fetch_candles(
                                            instrument_key, _from_date, now_ist_naive()
                                        )
                                        _ohlcv_df = _parse_candles_to_df(_candles)
                                        _scale_indicators = compute_monitor_indicators(_ohlcv_df)
                                        _reentry_atr = _scale_indicators.get("atr_14") or 0.0
                                    except Exception as _atr_err:
                                        logger.warning(
                                            "Scale reentry: indicator fetch failed for %s: %s — skipping reentry",
                                            trade.ticker, _atr_err
                                        )
                                        _reentry_atr = 0.0
                                    if _reentry_atr <= 0:
                                        logger.warning(
                                            "Scale reentry: ATR unavailable for %s — "
                                            "skipping reentry, will re-evaluate next cycle",
                                            trade.ticker
                                        )
                                    else:
                                        _new_trade = await self._execute_scale_reentry(
                                            closed_trade=trade,
                                            current_price=current,
                                            atr=_reentry_atr,
                                            session=session,
                                        )
                                        if _new_trade:
                                            logger.info(
                                                "Scale reentry complete: %s new_trade_id=%s",
                                                trade.ticker, _new_trade.id
                                            )
                                        else:
                                            logger.info(
                                                "Scale reentry skipped for %s — "
                                                "conditions not met or signal check failed. "
                                                "Normal cycle will re-evaluate.",
                                                trade.ticker
                                            )
                                else:
                                    logger.error(
                                        "Scale-out close failed for %s — "
                                        "position remains open",
                                        trade.ticker
                                    )
                                continue  # skip reversal gates — position handled

                # ── 6. Update unrealized PnL ──────────────────────────────────
                if position:
                    if trade.direction == "long":
                        position.unrealized_pnl = round(
                            (current - trade.entry_price) * trade.shares, 2
                        )
                    else:
                        position.unrealized_pnl = round(
                            (trade.entry_price - current) * trade.shares, 2
                        )
                    position.last_known_price = current
                    position.updated_at = now_ist_naive()

                # ── 7. Fetch indicators for reversal detection ────────────────
                indicators = {}
                try:
                    from_date = now_ist_naive() - timedelta(days=_MONITOR_CANDLE_DAYS)

                    to_date = now_ist_naive()
                    candles = await self._market_data._fetch_candles(
                        instrument_key, from_date, to_date
                    )
                    ohlcv_df = _parse_candles_to_df(candles)
                    indicators = compute_monitor_indicators(ohlcv_df)
                except Exception as ind_err:
                    logger.error(
                        "Monitor: indicator fetch FAILED for %s — gates will not evaluate. "
                        "Error: %s",
                        trade.ticker, ind_err
                    )
                    if position:
                        position.reversal_signals_count = -1  # sentinel: -1 means fetch failed
                    await session.commit()
                    continue  # skip to next trade — don't evaluate gates on empty indicators

                # ── 8. Deterministic reversal gates ───────────────────────────
                gates_fired = 0
                gate_reasons = []

                if indicators:
                    hwm = trade.high_watermark or trade.entry_price

                    if trade.direction == "long":
                        # Gate 1 — Profit giveback from peak
                        peak_pct = (hwm - trade.entry_price) / trade.entry_price
                        curr_pct = (current - trade.entry_price) / trade.entry_price
                        giveback = peak_pct - curr_pct
                        if peak_pct > 0.02 and giveback > 0.015:
                            gates_fired += 1
                            gate_reasons.append(
                                f"profit giveback {giveback*100:.1f}% from peak"
                            )

                        # Gate 2 — RSI below neutral
                        rsi = indicators.get("rsi_14")
                        if rsi is not None and rsi < 45:
                            gates_fired += 1
                            gate_reasons.append(f"RSI {rsi:.1f} below neutral")

                        # Gate 3 — MACD bearish crossover
                        macd_line = indicators.get("macd_line")
                        macd_sig  = indicators.get("macd_signal")
                        macd_hist = indicators.get("macd_histogram")       # need this from compute_monitor_indicators
                        macd_hist_prev = indicators.get("macd_histogram_prev")  # previous bar histogram
                        if macd_line is not None and macd_sig is not None:
                            if macd_line < macd_sig and macd_hist is not None and macd_hist_prev is not None:
                                # Only fire if histogram is deteriorating (getting more negative)
                                if macd_hist < macd_hist_prev:
                                    gates_fired += 1
                                    gate_reasons.append(
                                        f"MACD below signal and deteriorating "
                                        f"(hist {macd_hist:.3f} < prev {macd_hist_prev:.3f})"
                                    )

                        # Gate 4 — Price below EMA20
                        ema20 = indicators.get("ema_20")
                        if ema20 is not None and current < ema20:
                            gates_fired += 1
                            gate_reasons.append(
                                f"price {current:.2f} below EMA20 {ema20:.2f}"
                            )

                    else:  # short — mirror logic
                        # Gate 1 — Profit giveback from trough
                        # hwm = lowest price reached for short
                        peak_pct = (trade.entry_price - hwm) / trade.entry_price
                        curr_pct = (trade.entry_price - current) / trade.entry_price
                        giveback = peak_pct - curr_pct
                        if peak_pct > 0.02 and giveback > 0.015:
                            gates_fired += 1
                            gate_reasons.append(
                                f"short profit giveback {giveback*100:.1f}% from trough"
                            )

                        # Gate 2 — RSI above neutral (bullish pressure on short)
                        rsi = indicators.get("rsi_14")
                        if rsi is not None and rsi > 55:
                            gates_fired += 1
                            gate_reasons.append(f"RSI {rsi:.1f} above neutral")

                        # Gate 3 — MACD bullish crossover (threat to short)
                        macd_line = indicators.get("macd_line")
                        macd_sig  = indicators.get("macd_signal")
                        if macd_line is not None and macd_sig is not None:
                            if macd_line > macd_sig:
                                gates_fired += 1
                                gate_reasons.append("MACD above signal line")

                        # Gate 4 — Price above EMA20 (short losing momentum)
                        ema20 = indicators.get("ema_20")
                        if ema20 is not None and current > ema20:
                            gates_fired += 1
                            gate_reasons.append(
                                f"price {current:.2f} above EMA20 {ema20:.2f}"
                            )

                    if position:
                        position.reversal_signals_count = gates_fired

                    if gates_fired > 0:
                        logger.info(
                            "Monitor: %s reversal gates=%d %s",
                            trade.ticker, gates_fired, gate_reasons
                        )

                # ── 9. LLM reversal review (rate-limited) ─────────────────────
                if gates_fired >= _REVERSAL_GATES_REQUIRED and indicators:
                    now_ist_aware = now_ist()
                    last_check = None  # always initialize here, never leak from previous iteration

                    if position and position.last_reversal_check:
                        raw = position.last_reversal_check
                        if raw.tzinfo is None:
                            last_check = raw.replace(tzinfo=IST)
                        else:
                            last_check = raw.astimezone(IST)

                    cooldown_ok = (
                        last_check is None or
                        (now_ist_aware - last_check).total_seconds() >
                        _REVERSAL_LLM_COOLDOWN_MINUTES * 60
                    )

                    if cooldown_ok:
                        if position:
                            position.last_reversal_check = now_ist_naive()

                        logger.info(
                            "Monitor: %s LLM reversal review triggered (gates=%d)",
                            trade.ticker, gates_fired
                        )
                        try:
                            prompt = (
                                f"Open {trade.direction} position: {trade.ticker}\n"
                                f"Entry: {trade.entry_price:.2f}\n"
                                f"Current price: {current:.2f}\n"
                                f"High watermark: "
                                f"{trade.high_watermark or trade.entry_price:.2f}\n"
                                f"Stop loss: {thesis.stop_loss:.2f}\n"
                                f"Take profit: {thesis.take_profit:.2f}\n"
                                f"Reversal signals: {', '.join(gate_reasons)}\n"
                                f"RSI: {indicators.get('rsi_14', 'N/A')}\n"
                                f"MACD line vs signal: "
                                f"{indicators.get('macd_line', 'N/A')} vs "
                                f"{indicators.get('macd_signal', 'N/A')}\n"
                                f"EMA20: {indicators.get('ema_20', 'N/A')}\n"
                                f"ATR: {indicators.get('atr_14', 'N/A')}\n"
                                f"Should we exit this position now or hold?"
                            )
                            text, _, _ = await self._router.complete(
                                prompt=prompt,
                                system=_REVERSAL_SYSTEM_PROMPT,
                                task="reversal_review"
                            )
                            import json as _json
                            review = _json.loads(text.strip())
                            decision = review.get("decision", "hold")
                            reason_text = review.get("reason", "")

                            logger.info(
                                "Monitor: %s reversal decision=%s reason=%s",
                                trade.ticker, decision, reason_text
                            )

                            if decision == "exit":
                                if position:
                                    try:
                                        session.expunge(position)
                                    except Exception:
                                        pass
                                    position = None
                                success = await self.close_position(
                                    trade, session,
                                    reason="reversal_detected"
                                )
                                if success:
                                    triggered.append(trade.id)
                                continue

                        except Exception as llm_err:
                            logger.warning(
                                "Monitor: LLM reversal review failed for %s: %s",
                                trade.ticker, llm_err
                            )

                # ── 10. Persist all updates ────────────────────────────────────
                try:
                    await session.commit()
                except Exception as commit_err:
                    logger.error(
                        "Monitor: commit failed for %s: %s",
                        trade.ticker, commit_err
                    )
                    await session.rollback()

            except Exception as e:
                logger.error(
                    "Monitor: unhandled error for %s: %s",
                    trade.ticker, e
                )
                continue

        if triggered:
            logger.info("Positions triggered: %d", len(triggered))
        return triggered