"""
brokers/paper_broker.py — PaperBroker(BrokerInterface)

Full paper trading implementation. Combines:
  - Upstox sandbox for order API smoke testing (confirms request format is valid)
  - Upstox live data API for real prices (accurate P&L and risk calculations)
  - SQLite for persistent account state (capital carries forward across sessions)

Capital lifecycle:
  - First run ever: seeded from PAPER_INITIAL_CAPITAL in .env (default ₹1,00,000)
  - All subsequent runs: loaded from SQLite paper_account table
  - Cash decreases on buy fill, increases on sell fill
  - Total value = cash + sum(live price × quantity for each open position)
  - P&L persists across restarts — you start each day where you ended

Order simulation:
  - Limit orders: filled immediately at limit_price (simulated fill)
    In reality, limit orders may not fill. We simulate fill to keep
    paper trading moving. Slippage is not modelled — known limitation.
  - Stop orders: recorded, monitored by position monitor, filled at stop_price
    when live price crosses the stop level.
  - All orders also sent to Upstox sandbox to validate API format.

Live price fetching:
  - Uses Upstox MarketQuoteV3Api with a LIVE token (not sandbox token)
  - Market quote API is not available in sandbox
  - If live price fetch fails, last known price from SQLite is used

BROKER=paper in .env activates this broker.
Switch to BROKER=upstox when going live — PaperBroker is bypassed entirely.
"""
import asyncio
import logging
import time
import uuid
from datetime import datetime
from utils.time_utils import now_ist_naive
from typing import Optional

import upstox_client
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from brokers.base import BrokerInterface, OrderResult, Position, PortfolioState
from models.paper_trading import PaperAccount, PaperPosition, PaperOrder

logger = logging.getLogger(__name__)

_FILL_SLIPPAGE_PCT = 0.0005   # 0.05% simulated slippage on fills


class PaperBroker(BrokerInterface):
    """
    Paper trading broker.

    Initialization requires:
      - sandbox_token: Upstox sandbox token for order API smoke testing
      - live_token: Upstox live OAuth token for market data (real prices)
      - initial_capital: from PAPER_INITIAL_CAPITAL in .env (used only on first run)
      - session_factory: AsyncSessionLocal for SQLite persistence
    """

    def __init__(
        self,
        sandbox_token: str,
        live_token: str,
        initial_capital: float,
        session_factory,
        data_client
    ):
        self._sandbox_token = sandbox_token
        self._live_token = live_token
        self._initial_capital = initial_capital
        self._session_factory = session_factory

        # Sandbox client — for order smoke testing only
        sandbox_config = upstox_client.Configuration(sandbox=True)
        sandbox_config.access_token = sandbox_token
        self._sandbox_client = upstox_client.ApiClient(sandbox_config)
        self._sandbox_order_api = upstox_client.OrderApiV3(self._sandbox_client)

        # Live price fetching — uses UpstoxData directly via httpx REST
        # (SDK MarketQuoteV3Api not used — routes through sandbox in some configs)
        if data_client:
            self._data_client = data_client          # Reuse existing instance
        else:
            from market_data.upstox_data import UpstoxData
            self._data_client = UpstoxData(access_token=live_token)

        logger.info(
            "PaperBroker initialized: initial_capital=₹%.2f "
            "(used only if no existing account found in SQLite)",
            initial_capital
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Account state management
    # ─────────────────────────────────────────────────────────────────────────

    async def _get_or_create_account(self, session: AsyncSession) -> PaperAccount:
        """
        Load existing paper account from SQLite.
        If no account exists (first run ever), create one seeded with initial_capital.
        """
        result = await session.execute(select(PaperAccount).limit(1))
        account = result.scalar_one_or_none()

        if account is None:
            account = PaperAccount(
                id=str(uuid.uuid4()),
                cash=self._initial_capital,
                initial_capital=self._initial_capital,
                total_realized_pnl=0.0,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                created_at=now_ist_naive(),
                updated_at=now_ist_naive()
            )
            session.add(account)
            await session.flush()
            logger.info(
                "Paper account created for first time: "
                "cash=₹%.2f initial_capital=₹%.2f",
                account.cash, account.initial_capital
            )
        return account

    # ─────────────────────────────────────────────────────────────────────────
    # Live price fetching
    # ─────────────────────────────────────────────────────────────────────────

    async def _fetch_live_price(self, instrument_key: str) -> Optional[float]:
        """
        Fetch current LTP via UpstoxData.get_ltp() (httpx REST, analytics token).
        Returns None if fetch fails — caller uses last known price.
        """
        try:
            return await self._data_client.get_ltp(instrument_key)
        except Exception as e:
            logger.warning(
                "Live price fetch failed for %s: %s — will use last known price",
                instrument_key, str(e)
            )
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # Sandbox smoke test
    # ─────────────────────────────────────────────────────────────────────────

    async def _sandbox_smoke_test(self, body: upstox_client.PlaceOrderV3Request) -> Optional[str]:
        """
        Send order to Upstox sandbox to validate request format.
        Returns sandbox order_id on success, None on failure.
        Failure here does NOT block paper trade from executing —
        it only means the API format validation was skipped.
        """
        try:
            response = await asyncio.to_thread(
                self._sandbox_order_api.place_order, body
            )
            # Upstox v3 place_order returns MultiOrderV3Data with orders list
            order_id = None
            if response and response.data:
                data = response.data
                # Try direct order_id first (v2 style), then orders list (v3 style)
                if hasattr(data, "order_id") and data.order_id:
                    order_id = str(data.order_id)
                elif hasattr(data, "orders") and data.orders:
                    order_id = str(data.orders[0].order_id)
            if order_id:
                logger.info(
                    "Sandbox smoke test passed: order_id=%s ticker=%s",
                    order_id, body.instrument_token
                )
            return order_id
        except Exception as e:
            logger.warning(
                "Sandbox smoke test failed for %s: %s — paper trade will still execute",
                body.instrument_token, str(e)
            )
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # ORDER PLACEMENT
    # ─────────────────────────────────────────────────────────────────────────

    async def _place_limit_order_immediate(
        self,
        ticker: str,
        qty: int,
        side: str,
        limit_price: float,
        time_in_force: str = "day"
    ) -> OrderResult:
        """
        Immediate synchronous fill for exit/close orders.

        Called by place_limit_order(immediate=True).
        Fills at limit_price ± FILL_SLIPPAGE_PCT, deducts/restores cash,
        updates or closes PaperPosition, and writes PaperOrder audit record.

        This is the original instant-fill logic, preserved for exits only.
        Entry orders must use the async pending path (immediate=False).
        """
        _FILL_SLIPPAGE_PCT = 0.0005  # 5 bps

        start = time.monotonic()
        order_id = str(uuid.uuid4())
        instrument_key = self._data_client.get_instrument_key(ticker) or ticker
        transaction_type = "BUY" if side.lower() == "buy" else "SELL"
        realized_pnl = None

        if side.lower() == "buy":
            fill_price = round(limit_price * (1 + _FILL_SLIPPAGE_PCT), 2)
        else:
            fill_price = round(limit_price * (1 - _FILL_SLIPPAGE_PCT), 2)

        async with self._session_factory() as session:
            account = await self._get_or_create_account(session)
            cash_before = account.cash

            if side.lower() == "buy":
                required_cash = fill_price * qty
                if account.cash < required_cash:
                    logger.warning(
                        "Immediate fill rejected — insufficient cash: "
                        "required=₹%.2f available=₹%.2f ticker=%s",
                        required_cash, account.cash, ticker
                    )
                    return OrderResult(
                        order_id=order_id,
                        ticker=ticker,
                        status="rejected",
                        filled_price=None,
                        filled_qty=None,
                        submitted_at=now_ist_naive()
                    )
                account.cash = round(account.cash - required_cash, 2)
                account.updated_at = now_ist_naive()

                pos_result = await session.execute(
                    select(PaperPosition).where(PaperPosition.ticker == ticker)
                )
                position = pos_result.scalar_one_or_none()
                if position is None:
                    position = PaperPosition(
                        ticker=ticker,
                        instrument_key=instrument_key,
                        direction="long",
                        quantity=qty,
                        avg_entry_price=fill_price,
                        last_known_price=fill_price,
                        unrealized_pnl=0.0,
                        opened_at=now_ist_naive(),
                        updated_at=now_ist_naive(),
                    )
                    session.add(position)
                else:
                    total_qty  = position.quantity + qty
                    total_cost = (position.avg_entry_price * position.quantity) + (fill_price * qty)
                    position.avg_entry_price = round(total_cost / total_qty, 4)
                    position.quantity = total_qty
                    position.updated_at = now_ist_naive()

            else:  # sell
                pos_result = await session.execute(
                    select(PaperPosition).where(PaperPosition.ticker == ticker)
                )
                position = pos_result.scalar_one_or_none()
                if position is None or position.quantity < qty:
                    avail = position.quantity if position else 0
                    logger.warning(
                        "Immediate fill rejected — insufficient position: "
                        "ticker=%s required=%d available=%d",
                        ticker, qty, avail
                    )
                    return OrderResult(
                        order_id=order_id,
                        ticker=ticker,
                        status="rejected",
                        filled_price=None,
                        filled_qty=None,
                        submitted_at=now_ist_naive()
                    )

                realized_pnl = round((fill_price - position.avg_entry_price) * qty, 2)
                proceeds = round(fill_price * qty, 2)
                account.cash = round(account.cash + proceeds, 2)
                account.total_realized_pnl = round(
                    account.total_realized_pnl + realized_pnl, 2
                )
                account.total_trades += 1
                if realized_pnl > 0:
                    account.winning_trades += 1
                elif realized_pnl < 0:
                    account.losing_trades += 1
                account.updated_at = now_ist_naive()

                if position.quantity == qty:
                    await session.delete(position)
                else:
                    position.quantity -= qty
                    position.updated_at = now_ist_naive()

            paper_order = PaperOrder(
                id=order_id,
                ticker=ticker,
                instrument_key=instrument_key,
                order_type="limit",
                side=side.lower(),
                quantity=qty,
                limit_price=limit_price,
                fill_price=fill_price,
                status="filled",
                cash_before=cash_before,
                cash_after=account.cash,
                realized_pnl=realized_pnl,
                placed_at=now_ist_naive(),
                filled_at=now_ist_naive(),
                notes="immediate=True (exit/close order)"
            )
            session.add(paper_order)
            await session.commit()

        # Sandbox smoke test — non-blocking
        smoke_body = upstox_client.PlaceOrderV3Request(
            quantity=qty,
            product="D",
            validity="DAY",
            price=round(limit_price, 2),
            instrument_token=instrument_key,
            order_type="LIMIT",
            transaction_type=transaction_type,
            disclosed_quantity=0,
            trigger_price=0.0,
            is_amo=False,
            slice=False
        )
        await self._sandbox_smoke_test(smoke_body)

        latency = (time.monotonic() - start) * 1000
        logger.info(
            "Immediate paper limit fill: ticker=%s side=%s qty=%d "
            "limit=₹%.2f fill=₹%.2f cash_after=₹%.2f latency=%.0fms",
            ticker, side, qty, limit_price, fill_price, account.cash, latency
        )

        return OrderResult(
            order_id=order_id,
            ticker=ticker,
            status="filled",
            filled_price=fill_price,
            filled_qty=qty,
            submitted_at=now_ist_naive()
        )

    async def place_limit_order(
        self,
        ticker: str,
        qty: int,
        side: str,
        limit_price: float,
        time_in_force: str = "day",
        immediate: bool = False
    ) -> OrderResult:
        """
        Place a limit order.

        immediate=False (default): records a pending PaperOrder, returns
          status="pending". Fill happens asynchronously via simulate_pending_fills()
          on the next position monitor tick (candle-crossing + volume check).
          Used for all entry orders.

        immediate=True: fills synchronously at limit_price ± slippage bps.
          Executes the full cash/position update atomically in this call.
          Used for exit/close orders where monitor_positions() already confirmed
          price crossed the level — candle re-simulation would be redundant.
          Also used internally for compensation/reversal orders.
        """
        if immediate:
            return await self._place_limit_order_immediate(
                ticker, qty, side, limit_price, time_in_force
            )

        # ── Async pending path (default for all entry orders) ─────────────────
        order_id = str(uuid.uuid4())
        instrument_key = self._data_client.get_instrument_key(ticker) or ticker
        transaction_type = "BUY" if side.lower() == "buy" else "SELL"

        # Upfront cash reservation check for buys — reject immediately if
        # clearly insufficient. Conservative: use limit_price * qty as reservation.
        # Actual fill price includes slippage but we check limit_price here to
        # avoid holding cash we may not need if the order never fills.
        if side.lower() == "buy":
            async with self._session_factory() as session:
                account = await self._get_or_create_account(session)
                reserved = limit_price * qty
                if account.cash < reserved:
                    logger.warning(
                        "Insufficient paper cash for pending order: "
                        "required=₹%.2f available=₹%.2f ticker=%s",
                        reserved, account.cash, ticker
                    )
                    return OrderResult(
                        order_id=order_id,
                        ticker=ticker,
                        status="rejected",
                        filled_price=None,
                        filled_qty=None,
                        submitted_at=now_ist_naive()
                    )

        # Record pending order in paper_orders audit log
        async with self._session_factory() as session:
            account = await self._get_or_create_account(session)
            paper_order = PaperOrder(
                id=order_id,
                ticker=ticker,
                instrument_key=instrument_key,
                order_type="limit",
                side=side.lower(),
                quantity=qty,
                limit_price=limit_price,
                fill_price=None,
                status="pending",
                cash_before=account.cash,
                cash_after=account.cash,   # unchanged until fill
                placed_at=now_ist_naive()
            )
            session.add(paper_order)
            await session.commit()

        # Sandbox smoke test — format validation only, non-blocking
        smoke_body = upstox_client.PlaceOrderV3Request(
            quantity=qty,
            product="D",
            validity="DAY",
            price=round(limit_price, 2),
            instrument_token=instrument_key,
            order_type="LIMIT",
            transaction_type=transaction_type,
            disclosed_quantity=0,
            trigger_price=0.0,
            is_amo=False,
            slice=False
        )
        sandbox_id = await self._sandbox_smoke_test(smoke_body)

        logger.info(
            "Paper limit order PENDING: ticker=%s side=%s qty=%d "
            "limit=₹%.2f order_id=%s sandbox_id=%s — "
            "fill check on next monitor tick",
            ticker, side, qty, limit_price, order_id, sandbox_id
        )

        return OrderResult(
            order_id=order_id,
            ticker=ticker,
            status="pending",
            filled_price=None,
            filled_qty=None,
            submitted_at=now_ist_naive()
        )

    async def simulate_pending_fills(self) -> list[str]:
        """
        Check all pending limit orders against current OHLCV candle data.
        Called by position monitor every 5 minutes during market hours.

        Fill logic (deterministic candle-crossing):
          BUY  fills if candle low  <= limit_price  (price came down to our bid)
          SELL fills if candle high >= limit_price  (price came up to our ask)

        Volume check:
          Order qty must be < FILL_MAX_VOLUME_PCT of candle volume.
          Guards against simulating fills that would have moved the market.

        Slippage on confirmed fill:
          BUY:  fill_price = limit_price * (1 + FILL_SLIPPAGE_BPS/10000)
          SELL: fill_price = limit_price * (1 - FILL_SLIPPAGE_BPS/10000)

        Returns list of order_ids that were confirmed filled this tick.
        These are consumed by execution_agent.process_filled_entries().

        Stale entry expiry:
          Entries placed on a previous trading day are expired immediately.
          Prevents ghost fills where yesterday's limit is crossed by today's candle.

        EOD sweep:
          Orders with time_in_force="day" that are still pending at or after
          15:20 IST are cancelled automatically.

        Per-entry isolation:
          Each entry is processed in its own try/except with its own commit.
          A DB error on one entry does not abort processing of subsequent entries.
        """
        from models.paper_trading import PendingEntry
        from utils.time_utils import now_ist_naive
        import pytz

        FILL_SLIPPAGE_BPS = 5
        FILL_MAX_VOLUME_PCT = 0.05

        filled_order_ids: list[str] = []

        ist = pytz.timezone("Asia/Kolkata")
        now_ist_dt = datetime.now(ist)
        today_date = now_ist_dt.date()
        eod_cancel = (
            now_ist_dt.hour > 15 or
            (now_ist_dt.hour == 15 and now_ist_dt.minute >= 20)
        )

        async with self._session_factory() as session:
            pe_result = await session.execute(
                select(PendingEntry).where(PendingEntry.fill_status == "pending")
            )
            pending_entries = pe_result.scalars().all()

            if not pending_entries:
                return []

            logger.info(
                "simulate_pending_fills: checking %d pending entries",
                len(pending_entries)
            )

            for pe in pending_entries:
                # ── Per-entry isolation ───────────────────────────────────────
                try:

                    # ── Stale entry expiry ────────────────────────────────────
                    pe_placed_date = pe.placed_at.date() if pe.placed_at else None
                    if pe_placed_date and pe_placed_date < today_date:
                        pe.fill_status = "expired"
                        pe.filled_at = now_ist_naive()
                        po_result = await session.execute(
                            select(PaperOrder).where(PaperOrder.id == pe.order_id)
                        )
                        po = po_result.scalar_one_or_none()
                        if po:
                            po.status = "expired"
                            po.notes = (
                                f"Stale entry expired: placed={pe_placed_date} "
                                f"today={today_date}. "
                                f"Would have caused ghost fill against wrong day candle."
                            )
                        await session.commit()
                        logger.warning(
                            "Stale entry expired: order_id=%s ticker=%s "
                            "placed=%s today=%s",
                            pe.order_id, pe.ticker, pe_placed_date, today_date
                        )
                        continue

                    # ── EOD cancellation ──────────────────────────────────────
                    if eod_cancel and pe.time_in_force == "day":
                        pe.fill_status = "expired"
                        pe.filled_at = now_ist_naive()
                        po_result = await session.execute(
                            select(PaperOrder).where(PaperOrder.id == pe.order_id)
                        )
                        po = po_result.scalar_one_or_none()
                        if po:
                            po.status = "expired"
                            po.notes = "EOD cancellation: unfilled day order at 15:20 IST"
                        await session.commit()
                        logger.info(
                            "EOD cancel: pending entry order_id=%s ticker=%s",
                            pe.order_id, pe.ticker
                        )
                        continue

                    # ── Fetch today's OHLCV candle ────────────────────────────
                    try:
                        df = await self._data_client.get_ohlcv(pe.ticker, days=3)
                        if df.empty:
                            logger.warning(
                                "simulate_pending_fills: empty OHLCV for %s — skip tick",
                                pe.ticker
                            )
                            continue
                        candle = df.iloc[-1]
                        candle_high   = float(candle["high"])
                        candle_low    = float(candle["low"])
                        candle_volume = int(candle["volume"])
                    except Exception as e:
                        logger.warning(
                            "simulate_pending_fills: OHLCV fetch failed for %s: %s — skip tick",
                            pe.ticker, str(e)
                        )
                        continue

                    # ── Candle-crossing check ─────────────────────────────────
                    crossed = (
                        (pe.side == "buy"  and candle_low  <= pe.limit_price) or
                        (pe.side == "sell" and candle_high >= pe.limit_price)
                    )
                    if not crossed:
                        logger.debug(
                            "simulate_pending_fills: no cross for %s %s limit=%.2f "
                            "candle_low=%.2f candle_high=%.2f",
                            pe.ticker, pe.side, pe.limit_price, candle_low, candle_high
                        )
                        continue

                    # ── Volume check ──────────────────────────────────────────
                    if candle_volume > 0:
                        vol_pct = pe.quantity / candle_volume
                        if vol_pct > FILL_MAX_VOLUME_PCT:
                            logger.warning(
                                "simulate_pending_fills: volume check FAILED for %s — "
                                "order qty=%d is %.1f%% of candle volume=%d (max=%.1f%%). "
                                "Order remains pending.",
                                pe.ticker, pe.quantity,
                                vol_pct * 100, candle_volume, FILL_MAX_VOLUME_PCT * 100
                            )
                            continue

                    # ── Compute fill price with slippage ──────────────────────
                    if pe.side == "buy":
                        fill_price = round(pe.limit_price * (1 + FILL_SLIPPAGE_BPS / 10000), 2)
                    else:
                        fill_price = round(pe.limit_price * (1 - FILL_SLIPPAGE_BPS / 10000), 2)

                    # ── Cash availability check ───────────────────────────────
                    if pe.side == "buy":
                        account = await self._get_or_create_account(session)
                        required = fill_price * pe.quantity
                        if account.cash < required:
                            logger.warning(
                                "simulate_pending_fills: cash insufficient at fill time "
                                "for %s — required=₹%.2f available=₹%.2f. Cancelling.",
                                pe.ticker, required, account.cash
                            )
                            pe.fill_status = "cancelled"
                            pe.filled_at = now_ist_naive()
                            po_result = await session.execute(
                                select(PaperOrder).where(PaperOrder.id == pe.order_id)
                            )
                            po = po_result.scalar_one_or_none()
                            if po:
                                po.status = "cancelled"
                                po.notes = "Cancelled at fill time: insufficient cash"
                            await session.commit()
                            continue

                    # ── Confirmed fill — commit independently ─────────────────
                    pe.fill_status = "filled"
                    pe.fill_price = fill_price
                    pe.filled_at = now_ist_naive()

                    po_result = await session.execute(
                        select(PaperOrder).where(PaperOrder.id == pe.order_id)
                    )
                    po = po_result.scalar_one_or_none()
                    if po:
                        po.status = "filled"
                        po.fill_price = fill_price
                        po.filled_at = now_ist_naive()
                        po.notes = (
                            f"candle_low={candle_low:.2f} candle_high={candle_high:.2f} "
                            f"candle_volume={candle_volume}"
                        )

                    await session.commit()
                    filled_order_ids.append(pe.order_id)
                    logger.info(
                        "simulate_pending_fills: FILLED %s %s qty=%d "
                        "limit=₹%.2f fill=₹%.2f candle_low=%.2f candle_high=%.2f",
                        pe.ticker, pe.side, pe.quantity,
                        pe.limit_price, fill_price, candle_low, candle_high
                    )

                except Exception as entry_err:
                    # Per-entry isolation: log and skip, do NOT abort the loop.
                    logger.error(
                        "simulate_pending_fills: unexpected error on order_id=%s "
                        "ticker=%s — skipping. Error: %s",
                        pe.order_id, pe.ticker, str(entry_err)
                    )
                    try:
                        await session.rollback()
                    except Exception as rb_err:
                        logger.error(
                            "simulate_pending_fills: rollback failed for "
                            "order_id=%s: %s", pe.order_id, str(rb_err)
                        )

        logger.info(
            "simulate_pending_fills complete: %d filled, %d still pending",
            len(filled_order_ids),
            len(pending_entries) - len(filled_order_ids)
        )
        return filled_order_ids

    async def place_stop_order(
        self,
        ticker: str,
        qty: int,
        side: str,
        stop_price: float
    ) -> OrderResult:
        """
        Record a stop order in paper_orders as pending.
        Position monitor checks live price and triggers fill when crossed.
        Also sends to Upstox sandbox for format validation.
        """
        order_id = str(uuid.uuid4())

        async with self._session_factory() as session:
            account = await self._get_or_create_account(session)

            paper_order = PaperOrder(
                ticker=ticker,
                instrument_key=self._data_client.get_instrument_key(ticker) or ticker,
                order_type="stop",
                side=side.lower(),
                quantity=qty,
                limit_price=stop_price,
                fill_price=None,
                status="pending",
                cash_before=account.cash,
                cash_after=account.cash,
                placed_at=now_ist_naive(),
                notes=f"stop_price={stop_price}"
            )
            session.add(paper_order)
            await session.commit()

        # Sandbox smoke test
        transaction_type = "BUY" if side.lower() == "buy" else "SELL"
        smoke_body = upstox_client.PlaceOrderV3Request(
            quantity=qty,
            product="D",
            validity="DAY",
            price=0.0,
            instrument_token=self._data_client.get_instrument_key(ticker) or ticker,
            order_type="SL-M",
            transaction_type=transaction_type,
            disclosed_quantity=0,
            trigger_price=round(stop_price, 2),
            is_amo=False,
            slice=False
        )
        sandbox_id = await self._sandbox_smoke_test(smoke_body)

        logger.info(
            "Paper stop order recorded: ticker=%s side=%s qty=%d "
            "stop=₹%.2f paper_order_id=%s sandbox_id=%s",
            ticker, side, qty, stop_price, order_id, sandbox_id
        )

        return OrderResult(
            order_id=order_id,
            ticker=ticker,
            status="pending",
            filled_price=None,
            filled_qty=None,
            submitted_at=now_ist_naive()
        )

    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel a pending paper stop order.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                select(PaperOrder).where(
                    PaperOrder.id == order_id,
                    PaperOrder.status == "pending"
                )
            )
            order = result.scalar_one_or_none()
            if order:
                order.status = "cancelled"
                await session.commit()
                logger.info("Paper order cancelled: %s", order_id)
                return True

        logger.warning("Paper order not found or not cancellable: %s", order_id)
        return False

    # ─────────────────────────────────────────────────────────────────────────
    # ORDER STATUS
    # ─────────────────────────────────────────────────────────────────────────

    async def get_order_status(self, order_id: str) -> OrderResult:
        """
        Return authoritative status of a paper order.

        Check order PendingEntry first (source of truth for entry limit orders),
        then fall back to PaperOrder (covers stop orders, close orders, and
        entries that have been fully processed).

        Status mapping:
          PendingEntry.fill_status  → OrderResult.status
          "pending"                 → "pending"
          "filled"                  → "filled"
          "cancelled"               → "cancelled"
          "expired"                 → "expired"   (distinct from cancelled —
                                                   EOD sweep or stale date expiry)

        PaperOrder.status mapping (for orders not in PendingEntry):
          "pending"                 → "pending"
          "filled"                  → "filled"
          "cancelled"               → "cancelled"
          "expired"                 → "expired"
        """
        from models.paper_trading import PendingEntry

        async with self._session_factory() as session:
            # Check PendingEntry first — authoritative for entry limit orders
            pe_result = await session.execute(
                select(PendingEntry).where(PendingEntry.order_id == order_id)
            )
            pe = pe_result.scalar_one_or_none()
            if pe is not None:
                return OrderResult(
                    order_id=order_id,
                    ticker=pe.ticker,
                    status=pe.fill_status,   # "pending", "filled", "cancelled", "expired"
                    filled_price=pe.fill_price if pe.fill_status == "filled" else None,
                    filled_qty=pe.quantity if pe.fill_status == "filled" else None,
                    submitted_at=pe.placed_at
                )

            # Fall back to PaperOrder — covers stops, closes, and processed entries
            po_result = await session.execute(
                select(PaperOrder).where(PaperOrder.id == order_id)
            )
            order = po_result.scalar_one_or_none()
            if order is not None:
                return OrderResult(
                    order_id=order_id,
                    ticker=order.ticker,
                    status=order.status,
                    filled_price=order.fill_price,
                    filled_qty=order.quantity if order.status == "filled" else None,
                    submitted_at=order.placed_at
                )

            # Order not found in either table — return unknown
            logger.warning(
                "get_order_status: order_id=%s not found in PendingEntry "
                "or PaperOrder tables",
                order_id
            )
            return OrderResult(
                order_id=order_id,
                ticker="",
                status="unknown",
                filled_price=None,
                filled_qty=None,
                submitted_at=now_ist_naive()
            )

    # ─────────────────────────────────────────────────────────────────────────
    # POSITIONS
    # ─────────────────────────────────────────────────────────────────────────

    async def get_positions(self) -> list:
        """
        Return all open paper positions with current unrealized P&L.
        Fetches live prices from Upstox for accurate P&L.
        Falls back to last known price if live fetch fails.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                select(PaperPosition).where(PaperPosition.quantity > 0)
            )
            db_positions = result.scalars().all()

            if not db_positions:
                return []

            positions = []
            for p in db_positions:
                # Try to get live price
                live_price = await self._fetch_live_price(p.instrument_key)
                current_price = live_price if live_price else p.last_known_price

                # Update last known price in SQLite if we got a live price
                if live_price and live_price != p.last_known_price:
                    p.last_known_price = live_price
                    p.updated_at = now_ist_naive()

                # Calculate unrealized P&L
                if p.direction == "long":
                    unrealized_pnl = (current_price - p.avg_entry_price) * p.quantity
                else:
                    unrealized_pnl = (p.avg_entry_price - current_price) * p.quantity

                p.unrealized_pnl = round(unrealized_pnl, 2)
                market_value = round(current_price * p.quantity, 2)
                unrealized_pnl_pct = (
                    (unrealized_pnl / (p.avg_entry_price * p.quantity) * 100)
                    if p.avg_entry_price > 0 else 0.0
                )

                positions.append(Position(
                    ticker=p.ticker,
                    qty=p.quantity,
                    avg_entry_price=p.avg_entry_price,
                    current_price=current_price,
                    unrealized_pnl=round(unrealized_pnl, 2),
                    unrealized_pnl_pct=round(unrealized_pnl_pct, 3),
                    market_value=market_value
                ))

            await session.commit()
            logger.info("Paper positions fetched: count=%d", len(positions))
            return positions

    # ─────────────────────────────────────────────────────────────────────────
    # PORTFOLIO STATE
    # ─────────────────────────────────────────────────────────────────────────

    async def get_portfolio_state(self) -> PortfolioState:
        async with self._session_factory() as session:
            account = await self._get_or_create_account(session)
            await session.commit()
            # Snapshot primitives before session closes and account detaches
            cash               = round(account.cash, 2)
            total_realized_pnl = account.total_realized_pnl

        positions = await self.get_positions()

        position_market_value = sum(p.market_value for p in positions)
        total_value = round(cash + position_market_value, 2)
        day_pnl = sum(p.unrealized_pnl for p in positions)
        day_pnl_pct = (day_pnl / total_value * 100) if total_value > 0 else 0.0

        logger.info(
            "Paper portfolio: total=₹%.2f cash=₹%.2f positions=%d "
            "unrealized_pnl=₹%.2f total_realized_pnl=₹%.2f",
            total_value, cash, len(positions),
            day_pnl, total_realized_pnl
        )

        return PortfolioState(
            total_value=total_value,
            cash=cash,
            positions=positions,
            day_pnl=round(day_pnl, 2),
            day_pnl_pct=round(day_pnl_pct, 3)
        )

    # ─────────────────────────────────────────────────────────────────────────
    # LIVE QUOTE
    # ─────────────────────────────────────────────────────────────────────────

    async def get_live_quote(self, ticker: str) -> dict:
        """
        Fetch live price from Upstox live API.
        ticker is instrument_key format "NSE_EQ|<ISIN>".
        """
        ltp = await self._fetch_live_price(ticker)
        price = ltp if ltp else 0.0
        return {
            "ticker": ticker,
            "bid": price,
            "ask": price,
            "last": price,
            "volume": 0
        }

    # ─────────────────────────────────────────────────────────────────────────
    # MARKET STATUS
    # ─────────────────────────────────────────────────────────────────────────

    async def is_market_open(self) -> bool:
        """
        NSE time-based check — 09:15 to 15:30 IST, Mon–Fri.
        PaperBroker does not call market status API.
        """
        import pytz
        ist = pytz.timezone("Asia/Kolkata")
        now = datetime.now(ist)
        if now.weekday() >= 5:
            return False
        open_time  = now.replace(hour=9,  minute=15, second=0, microsecond=0)
        close_time = now.replace(hour=15, minute=30, second=0, microsecond=0)
        return open_time <= now <= close_time

    async def run(self, *args, **kwargs):
        raise NotImplementedError("PaperBroker.run() is not called directly.")

    # ─────────────────────────────────────────────────────────────────────────
    # PAPER TRADING STATS (extra — not in BrokerInterface)
    # ─────────────────────────────────────────────────────────────────────────

    async def get_paper_stats(self) -> dict:
        async with self._session_factory() as session:
            account = await self._get_or_create_account(session)
            await session.commit()
            # Snapshot all fields before session closes and account detaches
            initial_capital    = account.initial_capital
            cash               = account.cash
            total_realized_pnl = account.total_realized_pnl
            total_trades       = account.total_trades
            winning_trades     = account.winning_trades
            losing_trades      = account.losing_trades
            created_at         = account.created_at
            updated_at         = account.updated_at

        positions = await self.get_positions()
        position_value = sum(p.market_value for p in positions)
        total_value = round(cash + position_value, 2)
        total_return_pct = (
            (total_value - initial_capital) / initial_capital * 100
            if initial_capital > 0 else 0.0
        )
        win_rate = (
            winning_trades / total_trades * 100
            if total_trades > 0 else 0.0
        )

        return {
            "initial_capital":     initial_capital,
            "current_total_value": total_value,
            "cash":                cash,
            "position_value":      round(position_value, 2),
            "total_realized_pnl":  total_realized_pnl,
            "total_return_pct":    round(total_return_pct, 3),
            "total_trades":        total_trades,
            "winning_trades":      winning_trades,
            "losing_trades":       losing_trades,
            "win_rate_pct":        round(win_rate, 1),
            "open_positions":      len(positions),
            "account_created":     created_at.isoformat(),
            "last_updated":        updated_at.isoformat()
        }