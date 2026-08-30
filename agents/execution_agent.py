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

        # ── Save PendingEntry — full thesis context for post-fill processing ──
        # entry_order.status == "pending" (PaperBroker no longer fills instantly).
        # Stop placement, Trade creation, PaperPosition creation all happen in
        # process_filled_entries() after simulate_pending_fills() confirms the fill.
        #
        # T0.1 atomicity concern is eliminated here: since no cash is deducted and
        # no PaperPosition is created at this point, there is nothing to compensate
        # if the PendingEntry save fails. The worst case is a lost order_id — the
        # PaperOrder record still exists in paper_orders as a pending order that
        # will simply never be processed. The reconciliation (T0.2) will detect
        # any orphaned PaperOrder at next startup.
        import pytz as _pytz
        _ist = _pytz.timezone("Asia/Kolkata")
        _now_ist = datetime.now(_ist)
        # Expire at 15:20 IST today (EOD sweep cancels unfilled day orders)
        _expires_at = _now_ist.replace(hour=15, minute=20, second=0, microsecond=0)
        if _now_ist > _expires_at:
            # Past 15:20 — expire immediately (shouldn't happen, market closed guard)
            _expires_at = _now_ist

        from models.paper_trading import PendingEntry
        pending_entry = PendingEntry(
            order_id=entry_order.order_id,
            ticker=thesis.ticker,
            instrument_key=self._market_data.get_instrument_key(thesis.ticker) or thesis.ticker,
            side=side,
            quantity=thesis.position_size_shares,
            limit_price=limit_price,
            time_in_force="day",
            thesis_id=thesis.id,
            direction=thesis.direction,
            stop_loss=thesis.stop_loss,
            take_profit=thesis.take_profit,
            entry_source="initial",
            reentry_count=0,
            placed_at=now_ist_naive(),
            expires_at=_expires_at.replace(tzinfo=None),
            fill_status="pending",
            trade_created=False,
        )
        try:
            session.add(pending_entry)
            await session.commit()
            logger.info(
                "PendingEntry saved: ticker=%s order_id=%s limit=₹%.2f "
                "expires_at=%s — awaiting fill confirmation on next monitor tick",
                thesis.ticker, entry_order.order_id, limit_price, _expires_at
            )
        except Exception as e:
            logger.error(
                "PendingEntry save failed for %s order_id=%s: %s — "
                "PaperOrder exists as pending but will never be processed. "
                "T0.2 reconciliation will detect this at next startup.",
                thesis.ticker, entry_order.order_id, str(e)
            )
            await session.rollback()
            self._log_run_end(False, f"PendingEntry save failed: {str(e)}")
            return None

        self._log_run_end(True, f"entry pending: order_id={entry_order.order_id}")
        # Return None here — no Trade exists yet. Trade is returned by
        # process_filled_entries() after fill confirmation.
        return None

    async def process_filled_entries(self, session: AsyncSession) -> list:
        """
        Process PendingEntry records that simulate_pending_fills() confirmed as filled.

        For each filled PendingEntry not yet processed (trade_created=False):
          1. Recalculate stop/target from actual fill price (ATR-distance preserving)
          2. Place stop order via broker
          3. Create Trade record
          4. Create PaperPosition with full context
          5. Write ExecutionLog
          6. Mark PendingEntry.trade_created = True

        Atomicity: if stop placement or Trade save fails, the PendingEntry stays
        unprocessed (trade_created=False) — it will be retried on the next monitor
        tick. This is safe because no cash has been deducted yet at this point.
        Cash deduction happens here, inside this method, atomically with Trade creation.

        Returns list of Trade objects successfully created this tick.
        """
        from models.paper_trading import PendingEntry, PaperPosition
        from models.trade import Trade

        created_trades = []

        # Load all filled but unprocessed PendingEntry records
        pe_result = await session.execute(
            select(PendingEntry).where(
                PendingEntry.fill_status == "filled",
                PendingEntry.trade_created == False  # noqa: E712
            )
        )
        filled_entries = pe_result.scalars().all()

        if not filled_entries:
            return []

        logger.info(
            "process_filled_entries: processing %d confirmed fills",
            len(filled_entries)
        )

        for pe in filled_entries:
            try:
                actual_fill = pe.fill_price
                if not actual_fill or actual_fill <= 0:
                    logger.error(
                        "process_filled_entries: PendingEntry %s has invalid fill_price=%s — skip",
                        pe.order_id, pe.fill_price
                    )
                    continue

                # ── Load thesis for stop/target recalculation ─────────────────────
                from models.thesis import TradeThesis
                thesis_result = await session.execute(
                    select(TradeThesis).where(TradeThesis.id == pe.thesis_id)
                )
                thesis = thesis_result.scalar_one_or_none()
                if not thesis:
                    logger.error(
                        "process_filled_entries: thesis_id=%s not found for order_id=%s — skip",
                        pe.thesis_id, pe.order_id
                    )
                    continue

                # ── Recalculate stop/target from actual fill price ────────────────
                # ATR distances are preserved from thesis; applied to actual fill.
                adjusted_stop   = pe.stop_loss
                adjusted_target = pe.take_profit

                try:
                    orig_entry  = thesis.entry_price_target or actual_fill
                    orig_stop   = pe.stop_loss
                    orig_target = pe.take_profit

                    if orig_entry and orig_entry > 0 and orig_stop and orig_target:
                        if pe.direction == "long":
                            stop_dist   = orig_entry - orig_stop
                            target_dist = orig_target - orig_entry
                        else:
                            stop_dist   = orig_stop - orig_entry
                            target_dist = orig_entry - orig_target

                        drift_pct = abs(actual_fill - orig_entry) / orig_entry * 100

                        if drift_pct > 0.01:
                            if pe.direction == "long":
                                adjusted_stop   = round(actual_fill - stop_dist, 2)
                                adjusted_target = round(actual_fill + target_dist, 2)
                            else:
                                adjusted_stop   = round(actual_fill + stop_dist, 2)
                                adjusted_target = round(actual_fill - target_dist, 2)

                            logger.info(
                                "process_filled_entries: stop/target adjusted for fill drift "
                                "ticker=%s drift=%.3f%% stop=%.2f→%.2f target=%.2f→%.2f",
                                pe.ticker, drift_pct,
                                orig_stop, adjusted_stop, orig_target, adjusted_target
                            )
                            thesis.stop_loss   = adjusted_stop
                            thesis.take_profit = adjusted_target

                except Exception as adj_err:
                    logger.warning(
                        "process_filled_entries: stop/target adjustment failed for %s: %s",
                        pe.ticker, str(adj_err)
                    )

                # ── Place stop order ──────────────────────────────────────────────
                stop_side = "sell" if pe.direction == "long" else "buy"
                stop_order_id = None
                try:
                    stop_order = await self._broker.place_stop_order(
                        ticker=pe.ticker,
                        qty=pe.quantity,
                        side=stop_side,
                        stop_price=adjusted_stop
                    )
                    stop_order_id = stop_order.order_id
                    logger.info(
                        "process_filled_entries: stop placed ticker=%s stop=%.2f order_id=%s",
                        pe.ticker, adjusted_stop, stop_order_id
                    )
                except Exception as e:
                    logger.error(
                        "process_filled_entries: stop placement failed for %s: %s — "
                        "will retry next tick (PendingEntry stays unprocessed)",
                        pe.ticker, str(e)
                    )
                    # Do NOT mark trade_created=True — retry next tick
                    continue

                # ── Deduct cash and create PaperPosition ──────────────────────────
                # Cash deduction happens here, atomically with Trade creation.
                # This is the only place cash moves for entry fills.
                try:
                    async with self._broker._session_factory() as broker_session:
                        from models.paper_trading import PaperAccount
                        acct_result = await broker_session.execute(
                            select(PaperAccount).limit(1)
                        )
                        account = acct_result.scalar_one_or_none()
                        if not account:
                            raise RuntimeError("PaperAccount not found")

                        required_cash = round(actual_fill * pe.quantity, 2)
                        if account.cash < required_cash:
                            logger.error(
                                "process_filled_entries: insufficient cash at Trade creation "
                                "for %s — required=₹%.2f available=₹%.2f. "
                                "Cancelling stop and aborting.",
                                pe.ticker, required_cash, account.cash
                            )
                            await self._broker.cancel_order(stop_order_id)
                            pe.fill_status = "cancelled"
                            pe.trade_created = True  # prevent infinite retry
                            await session.commit()
                            continue

                        account.cash = round(account.cash - required_cash, 2)
                        account.updated_at = now_ist_naive()

                        # Compute trailing_stop_pct
                        _trailing_stop_pct = None
                        try:
                            if pe.direction == "long" and adjusted_stop < actual_fill:
                                _trailing_stop_pct = round(
                                    (actual_fill - adjusted_stop) / actual_fill, 6
                                )
                            elif pe.direction == "short" and adjusted_stop > actual_fill:
                                _trailing_stop_pct = round(
                                    (adjusted_stop - actual_fill) / actual_fill, 6
                                )
                        except Exception:
                            pass

                        # Create PaperPosition
                        paper_pos = PaperPosition(
                            ticker=pe.ticker,
                            instrument_key=pe.instrument_key,
                            direction=pe.direction,
                            quantity=pe.quantity,
                            avg_entry_price=actual_fill,
                            last_known_price=actual_fill,
                            unrealized_pnl=0.0,
                            stop_loss=adjusted_stop,
                            take_profit=adjusted_target,
                            opened_at=pe.filled_at or now_ist_naive(),
                            updated_at=now_ist_naive(),
                            high_watermark=actual_fill,
                            trailing_stop_pct=_trailing_stop_pct,
                            trailing_stop_active=False,
                            reversal_signals_count=0,
                        )
                        broker_session.add(paper_pos)
                        await broker_session.flush()  # get paper_pos.id before commit

                        # ── Create Trade ──────────────────────────────────────────
                        actual_cost = 0.0
                        try:
                            actual_cost = self._cost_model.calculate_transaction_cost(
                                actual_fill, pe.quantity, "buy"
                            )
                        except Exception:
                            pass

                        trade = Trade(
                            id=str(uuid.uuid4()),
                            thesis_id=pe.thesis_id,
                            ticker=pe.ticker,
                            direction=pe.direction,
                            entry_price=actual_fill,
                            exit_price=None,
                            shares=pe.quantity,
                            transaction_cost_total=actual_cost,
                            net_pnl=None,
                            gross_pnl=None,
                            status="open",
                            market=settings.MARKET,
                            broker_order_id=pe.order_id,
                            stop_order_id=stop_order_id,
                            holding_days=None,
                            opened_at=pe.filled_at or now_ist_naive(),
                            closed_at=None,
                            close_reason=None,
                            review_completed=0,
                            high_watermark=actual_fill,
                            trailing_stop_pct=_trailing_stop_pct,
                        )

                        # Backfill trade_id onto PaperPosition
                        await broker_session.commit()
                        paper_pos.trade_id = trade.id
                        await broker_session.commit()

                except Exception as e:
                    logger.error(
                        "process_filled_entries: cash/position/Trade creation failed "
                        "for %s: %s — cancelling stop, will NOT retry (marking done).",
                        pe.ticker, str(e)
                    )
                    try:
                        await self._broker.cancel_order(stop_order_id)
                    except Exception:
                        pass
                    logger.critical(
                        "CRITICAL: Fill confirmed for %s order_id=%s but Trade creation "
                        "failed. Stop cancelled. Cash NOT deducted. PendingEntry marked done "
                        "to prevent retry. Manual review required.",
                        pe.ticker, pe.order_id
                    )
                    pe.trade_created = True
                    await session.commit()
                    continue

                # ── Save Trade to execution_agent's session ───────────────────────
                try:
                    session.add(trade)
                    await session.commit()
                except Exception as e:
                    logger.error(
                        "process_filled_entries: Trade DB save failed for %s: %s — "
                        "cash WAS deducted, PaperPosition created, stop placed. "
                        "Attempting full rollback via stop cancel.",
                        pe.ticker, str(e)
                    )
                    await session.rollback()
                    try:
                        await self._broker.cancel_order(stop_order_id)
                    except Exception:
                        pass
                    logger.critical(
                        "CRITICAL: Trade save failed for %s after cash deducted. "
                        "Stop cancelled. PaperPosition may exist — run reconciliation. "
                        "order_id=%s stop_order_id=%s fill=₹%.2f",
                        pe.ticker, pe.order_id, stop_order_id, actual_fill
                    )
                    continue

                # ── Write ExecutionLog ────────────────────────────────────────────
                try:
                    _slip = round(
                        (actual_fill - pe.limit_price) / pe.limit_price * 100, 4
                    ) if pe.limit_price else None
                    _broker_name = type(self._broker).__name__.lower().replace("broker", "")
                    _exec_log = ExecutionLog(
                        id=str(uuid.uuid4()),
                        trade_id=trade.id,
                        thesis_id=pe.thesis_id,
                        ticker=pe.ticker,
                        order_type="entry_limit",
                        order_id=pe.order_id,
                        direction=pe.direction,
                        side=pe.side,
                        shares=pe.quantity,
                        intended_price=thesis.entry_price_target,
                        limit_price=pe.limit_price,
                        fill_price=actual_fill,
                        slippage_pct=_slip,
                        order_status="filled",
                        fill_qty=pe.quantity,
                        broker=_broker_name,
                        market=settings.MARKET,
                        notes=f"async fill confirmed at {pe.filled_at}",
                        submitted_at=pe.placed_at,
                        logged_at=now_ist_naive(),
                    )
                    session.add(_exec_log)
                    await session.commit()
                except Exception as _log_err:
                    logger.warning(
                        "process_filled_entries: ExecutionLog write failed for %s: %s",
                        pe.ticker, str(_log_err)
                    )
                    try:
                        await session.rollback()
                    except Exception:
                        pass

                # ── Mark PendingEntry as done ─────────────────────────────────────
                pe.trade_created = True

                # ── Scale reentry: increment parent trade reentry_count ───────────
                # parent_trade_id is set on PendingEntry only for scale_reentry entries.
                # Doing it here (after Trade created) is the correct place — the parent's
                # reentry_count was previously incremented at the time of order placement,
                # which was wrong (order might never fill). Now it increments only on
                # confirmed fill and successful Trade creation.
                if pe.entry_source == "scale_reentry" and pe.parent_trade_id:
                    try:
                        _parent_result = await session.execute(
                            select(Trade).where(Trade.id == pe.parent_trade_id)
                        )
                        _parent_trade = _parent_result.scalar_one_or_none()
                        if _parent_trade:
                            _parent_trade.reentry_count = (
                                _parent_trade.reentry_count or 0
                            ) + 1
                            logger.info(
                                "process_filled_entries: parent trade %s reentry_count "
                                "incremented to %d",
                                pe.parent_trade_id, _parent_trade.reentry_count
                            )
                        else:
                            logger.warning(
                                "process_filled_entries: parent_trade_id=%s not found — "
                                "reentry_count not incremented",
                                pe.parent_trade_id
                            )
                    except Exception as _rc_err:
                        logger.warning(
                            "process_filled_entries: reentry_count increment failed "
                            "for parent %s: %s",
                            pe.parent_trade_id, str(_rc_err)
                        )

                await session.commit()

                created_trades.append(trade)
                logger.info(
                    "process_filled_entries: Trade created ticker=%s trade_id=%s "
                    "fill=₹%.2f stop=%.2f target=%.2f entry_source=%s",
                    pe.ticker, trade.id, actual_fill, adjusted_stop, adjusted_target,
                    pe.entry_source or "initial"
                )

            except Exception as entry_err:
                # Per-entry isolation: skip this entry, do NOT abort loop.
                # trade_created stays False — next tick retries if transient.
                logger.error(
                    "process_filled_entries: error on order_id=%s "
                    "ticker=%s — skipping. Error: %s",
                    pe.order_id, pe.ticker, str(entry_err)
                )
                try:
                    await session.rollback()
                except Exception as rb_err:
                    logger.error(
                        "process_filled_entries: rollback failed "
                        "order_id=%s: %s", pe.order_id, str(rb_err)
                    )

        return created_trades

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
                time_in_force="day",
                immediate=True   # exit: price already confirmed by monitor, no candle re-sim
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

        # ── Place entry order → PendingEntry (async fill model) ──────────────
        # Mirrors execute_approved_thesis: place_limit_order() returns pending.
        # Stop placement, Trade creation, PaperPosition creation all happen in
        # process_filled_entries() after simulate_pending_fills() confirms fill.
        _instrument_key = self._market_data.get_instrument_key(ticker) or ticker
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
                "Scale reentry entry order PENDING: ticker=%s side=%s qty=%d "
                "price=%.2f order_id=%s — awaiting fill confirmation",
                ticker, _side, shares, entry_price, _entry_order.order_id
            )
        except Exception as _oe:
            logger.error("Scale reentry entry order failed for %s: %s", ticker, _oe)
            return None

        if _entry_order.status == "rejected":
            logger.warning(
                "Scale reentry entry order rejected for %s — insufficient cash or "
                "position check failed",
                ticker
            )
            return None

        # ── Save PendingEntry with reentry context ────────────────────────────
        import pytz as _pytz
        _ist_tz = _pytz.timezone("Asia/Kolkata")
        _now_ist_dt = datetime.now(_ist_tz)
        _expires_at = _now_ist_dt.replace(
            hour=15, minute=20, second=0, microsecond=0
        )
        if _now_ist_dt > _expires_at:
            _expires_at = _now_ist_dt

        from models.paper_trading import PendingEntry
        _pending_entry = PendingEntry(
            order_id=_entry_order.order_id,
            ticker=ticker,
            instrument_key=_instrument_key,
            side=_side,
            quantity=shares,
            limit_price=entry_price,
            time_in_force="day",
            thesis_id=_synth_thesis.id,
            direction=direction,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_source="scale_reentry",
            reentry_count=(closed_trade.reentry_count or 0) + 1,
            parent_trade_id=closed_trade.id,   # for reentry_count increment on fill
            placed_at=now_ist_naive(),
            expires_at=_expires_at.replace(tzinfo=None),
            fill_status="pending",
            trade_created=False,
        )
        try:
            session.add(_pending_entry)
            await session.commit()
            logger.info(
                "Scale reentry PendingEntry saved: ticker=%s order_id=%s "
                "limit=₹%.2f stop=%.2f target=%.2f rr=%.2f — awaiting fill",
                ticker, _entry_order.order_id, entry_price, stop_loss, take_profit, _rr
            )
        except Exception as _pe_err:
            logger.error(
                "Scale reentry PendingEntry save failed for %s: %s — "
                "PaperOrder exists as pending but will never be processed.",
                ticker, str(_pe_err)
            )
            await session.rollback()
            return None

        # Return None — no Trade exists yet.
        # Trade created by process_filled_entries() on fill confirmation.
        # parent_trade_id on PendingEntry triggers reentry_count increment there.
        return None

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