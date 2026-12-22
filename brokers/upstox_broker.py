"""
brokers/upstox_broker.py — UpstoxBroker(BrokerInterface)

Uses official upstox_client Python SDK (pip install upstox-python-sdk).

SANDBOX MODE (UPSTOX_SANDBOX=true):
  Upstox sandbox only supports order placement APIs:
    - Place Order V3, Modify Order V3, Cancel Order V3
  All other APIs (portfolio, positions, funds, quotes, market status)
  are NOT available and throw "This API is not available in sandbox mode".
  In sandbox mode these methods return zeros/empty — not fake values.

  UpstoxBroker in sandbox is used ONLY as an order format smoke tester
  inside PaperBroker (BROKER=paper). Do not use UpstoxBroker directly
  for paper trading — use PaperBroker which owns all portfolio state.

LIVE MODE (UPSTOX_SANDBOX=false):
  All APIs available. Use when BROKER=upstox for real money trading.
  Access token must be refreshed daily via generate_token.py.

Instrument key format: "NSE_EQ|<ISIN>"  e.g. "NSE_EQ|INE009A01021"
Ticker→instrument_key mapping lives in config/nse_instruments.json.
"""
import asyncio
import logging
import time
import httpx
import pytz
from datetime import datetime

import upstox_client
from upstox_client.rest import ApiException
from utils.time_utils import now_ist_naive
from brokers.base import BrokerInterface, OrderResult, Position, PortfolioState

logger = logging.getLogger(__name__)

_API_VERSION = "2.0"
_RETRY_ATTEMPTS = 3
_RETRY_BASE_DELAY = 1.0

# These constants are removed — PaperBroker owns portfolio state in paper mode




def _build_configuration(sandbox: bool, access_token: str) -> upstox_client.Configuration:
    """Build upstox_client Configuration for sandbox or live mode."""
    config = upstox_client.Configuration(sandbox=sandbox)
    # The SDK caches the first Configuration instance globally and returns a
    # copy on later calls, ignoring constructor arguments. Set mode/hosts
    # explicitly so creating a sandbox config cannot poison a live config.
    config.sandbox = bool(sandbox)
    config.host = "https://api-sandbox.upstox.com" if sandbox else "https://api.upstox.com"
    config.order_host = (
        "https://api-sandbox.upstox.com" if sandbox else "https://api-hft.upstox.com"
    )
    config.access_token = access_token
    return config


class UpstoxBroker(BrokerInterface):
    """
    Upstox broker implementation.

    Sandbox mode:
      - Order placement/modification/cancellation → Upstox sandbox API
      - Portfolio, positions, funds, quotes, market status → safe defaults
        (these APIs are not available in sandbox per official Upstox docs)

    Live mode:
      - All APIs → Upstox live API
    """

    def __init__(self, access_token: str, sandbox: bool = True):
        self._sandbox = sandbox
        self._access_token = access_token

        config = _build_configuration(sandbox, access_token)
        client = upstox_client.ApiClient(config)

        # Only order APIs work in sandbox — instantiate all for live compatibility
        self._order_api_v3 = upstox_client.OrderApiV3(client)
        self._order_api    = upstox_client.OrderApi(client)
        self._portfolio_api = upstox_client.PortfolioApi(client)
        self._user_api      = upstox_client.UserApi(client)
        self._market_quote_v3_api = upstox_client.MarketQuoteV3Api(client)

        # Live client config for non-sandbox APIs that need live token
        # even when system is in sandbox order mode
        if sandbox:
            live_config = upstox_client.Configuration()
            live_config.access_token = access_token
            self._live_client = upstox_client.ApiClient(live_config)
        else:
            self._live_client = client

        mode = "SANDBOX" if sandbox else "LIVE"
        logger.info("UpstoxBroker initialized in %s mode", mode)

    async def _run_with_retry(self, func, *args, **kwargs):
        """Execute a blocking upstox_client SDK call with retry + backoff."""
        last_error = None
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                return await asyncio.to_thread(func, *args, **kwargs)
            except ApiException as e:
                last_error = e
                wait = _RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    "Upstox API error (attempt %d/%d): status=%d body=%s. Retrying in %.1fs",
                    attempt + 1, _RETRY_ATTEMPTS, e.status, str(e.body)[:200], wait
                )
                await asyncio.sleep(wait)
            except Exception as e:
                last_error = e
                wait = _RETRY_BASE_DELAY * (2 ** attempt)
                logger.error(
                    "Upstox unexpected error (attempt %d/%d): %s",
                    attempt + 1, _RETRY_ATTEMPTS, str(e)
                )
                await asyncio.sleep(wait)
        raise RuntimeError(
            f"UpstoxBroker failed after {_RETRY_ATTEMPTS} attempts: {last_error}"
        )

    def _parse_order_status(self, upstox_status: str) -> str:
        """Map Upstox order status strings to internal status."""
        status_map = {
            "open":                                    "pending",
            "pending":                                 "pending",
            "after market order req received":         "pending",
            "modified after market order req received":"pending",
            "not modified":                            "pending",
            "not cancelled":                           "pending",
            "validation pending":                      "pending",
            "put order req received":                  "pending",
            "put order pending":                       "pending",
            "confirm":                                 "pending",
            "trigger pending":                         "pending",
            "complete":                                "filled",
            "cancelled":                               "cancelled",
            "rejected":                                "rejected",
        }
        return status_map.get(str(upstox_status).lower(), "pending")

    # ─────────────────────────────────────────────────────────────────────────
    # ORDER PLACEMENT — supported in sandbox
    # ─────────────────────────────────────────────────────────────────────────

    async def place_limit_order(
        self,
        ticker: str,
        qty: int,
        side: str,
        limit_price: float,
        time_in_force: str = "day"
    ) -> OrderResult:
        """
        Place a limit order using OrderApiV3.place_order.
        Supported in both sandbox and live mode.
        ticker: instrument_key format "NSE_EQ|<ISIN>"
        """
        start = time.monotonic()
        transaction_type = "BUY" if side.lower() == "buy" else "SELL"

        body = upstox_client.PlaceOrderV3Request(
            quantity=qty,
            product="D",
            validity="DAY",
            price=round(limit_price, 2),
            instrument_token=ticker,
            order_type="LIMIT",
            transaction_type=transaction_type,
            disclosed_quantity=0,
            trigger_price=0.0,
            is_amo=False,
            slice=False
        )

        logger.info(
            "Placing limit order: ticker=%s side=%s qty=%d price=%.2f sandbox=%s",
            ticker, side, qty, limit_price, self._sandbox
        )

        try:
            response = await self._run_with_retry(
                self._order_api_v3.place_order, body
            )
            order_id = response.data.order_id if response.data else "unknown"
            latency = (time.monotonic() - start) * 1000
            logger.info(
                "Limit order placed: order_id=%s latency=%.0fms", order_id, latency
            )
            return OrderResult(
                order_id=str(order_id),
                ticker=ticker,
                status="pending",
                filled_price=None,
                filled_qty=None,
                submitted_at=now_ist_naive()
            )
        except Exception as e:
            logger.error("Limit order failed for %s: %s", ticker, str(e))
            raise

    async def place_stop_order(
        self,
        ticker: str,
        qty: int,
        side: str,
        stop_price: float
    ) -> OrderResult:
        """
        Place a SL-M (Stop Loss Market) order using OrderApiV3.place_order.
        Supported in both sandbox and live mode.
        """
        start = time.monotonic()
        transaction_type = "BUY" if side.lower() == "buy" else "SELL"

        body = upstox_client.PlaceOrderV3Request(
            quantity=qty,
            product="D",
            validity="DAY",
            price=0.0,
            instrument_token=ticker,
            order_type="SL-M",
            transaction_type=transaction_type,
            disclosed_quantity=0,
            trigger_price=round(stop_price, 2),
            is_amo=False,
            slice=False
        )

        logger.info(
            "Placing stop order: ticker=%s side=%s qty=%d stop=%.2f sandbox=%s",
            ticker, side, qty, stop_price, self._sandbox
        )

        try:
            response = await self._run_with_retry(
                self._order_api_v3.place_order, body
            )
            order_id = response.data.order_id if response.data else "unknown"
            latency = (time.monotonic() - start) * 1000
            logger.info(
                "Stop order placed: order_id=%s latency=%.0fms", order_id, latency
            )
            return OrderResult(
                order_id=str(order_id),
                ticker=ticker,
                status="pending",
                filled_price=None,
                filled_qty=None,
                submitted_at=now_ist_naive()
            )
        except Exception as e:
            logger.error("Stop order failed for %s: %s", ticker, str(e))
            raise

    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an open order using OrderApiV3.cancel_order.
        Supported in both sandbox and live mode.
        """
        logger.info("Cancelling order: %s sandbox=%s", order_id, self._sandbox)
        try:
            await self._run_with_retry(
                self._order_api_v3.cancel_order, order_id
            )
            logger.info("Order cancelled: %s", order_id)
            return True
        except Exception as e:
            logger.error("Failed to cancel order %s: %s", order_id, str(e))
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # ORDER STATUS — not available in sandbox, live only
    # ─────────────────────────────────────────────────────────────────────────

    async def get_order_status(self, order_id: str) -> OrderResult:
        """
        Get order status.
        SANDBOX: returns a pending OrderResult — order status API not available.
        LIVE: calls OrderApi.get_order_details.
        """
        if self._sandbox:
            logger.debug(
                "get_order_status: sandbox mode — returning pending status for %s", order_id
            )
            return OrderResult(
                order_id=order_id,
                ticker="",
                status="pending",
                filled_price=None,
                filled_qty=None,
                submitted_at=now_ist_naive()
            )

        # Live mode
        live_order_api = upstox_client.OrderApi(self._live_client)
        response = await self._run_with_retry(
            live_order_api.get_order_details, order_id, _API_VERSION
        )
        data = response.data
        internal_status = self._parse_order_status(data.status if data else "pending")
        filled_price = float(data.average_price) if data and data.average_price else None
        filled_qty   = int(data.filled_quantity)  if data and data.filled_quantity else None

        return OrderResult(
            order_id=order_id,
            ticker=data.instrument_token if data else "",
            status=internal_status,
            filled_price=filled_price,
            filled_qty=filled_qty,
            submitted_at=now_ist_naive()
        )

    # ─────────────────────────────────────────────────────────────────────────
    # PORTFOLIO / POSITIONS — not available in sandbox, live only
    # ─────────────────────────────────────────────────────────────────────────

    async def get_positions(self) -> list:
        """
        Get open positions.
        SANDBOX: returns empty list — positions API not available in sandbox.
        LIVE: calls PortfolioApi.get_positions.
        """
        if self._sandbox:
            logger.debug("get_positions: sandbox mode — returning empty positions list")
            return []

        # Live mode
        start = time.monotonic()
        live_portfolio_api = upstox_client.PortfolioApi(self._live_client)
        try:
            response = await self._run_with_retry(
                live_portfolio_api.get_positions, _API_VERSION
            )
            positions = []
            raw_data = response.data if response and response.data else []

            for p in raw_data:
                net_qty = int(p.net_quantity) if p.net_quantity else 0
                if net_qty == 0:
                    continue

                avg_price       = float(p.average_price)    if p.average_price    else 0.0
                last_price      = float(p.last_price)        if p.last_price       else avg_price
                unrealized_pnl  = float(p.unrealised_profit) if p.unrealised_profit else 0.0
                market_value    = last_price * abs(net_qty)
                unrealized_pnl_pct = (
                    (unrealized_pnl / (avg_price * abs(net_qty)) * 100)
                    if avg_price > 0 and net_qty != 0 else 0.0
                )

                positions.append(Position(
                    ticker=str(p.instrument_token),
                    qty=net_qty,
                    avg_entry_price=avg_price,
                    current_price=last_price,
                    unrealized_pnl=unrealized_pnl,
                    unrealized_pnl_pct=round(unrealized_pnl_pct, 3),
                    market_value=round(market_value, 2)
                ))

            latency = (time.monotonic() - start) * 1000
            logger.info("Positions fetched: count=%d latency=%.0fms", len(positions), latency)
            return positions

        except Exception as e:
            logger.error("Failed to fetch positions: %s", str(e))
            return []

    async def get_portfolio_state(self) -> PortfolioState:
        """
        Get portfolio state.
        SANDBOX: returns mock ₹10 lakh portfolio — funds API not available in sandbox.
        LIVE: calls UserApi.get_user_fund_margin with segment="SEC".
        """
        if self._sandbox:
            # Funds API not available in sandbox.
            # In paper trading mode (BROKER=paper), PaperBroker owns portfolio state.
            # UpstoxBroker in sandbox mode is used only for order smoke testing.
            # Return zeros — dashboard will show paper stats via /api/paper/stats instead.
            logger.debug(
                "get_portfolio_state: sandbox mode — "
                "use PaperBroker or switch to BROKER=upstox live mode for real data"
            )
            return PortfolioState(
                total_value=0.0,
                cash=0.0,
                positions=[],
                day_pnl=0.0,
                day_pnl_pct=0.0
            )

        # Live mode
        start = time.monotonic()
        try:
            live_user_api = upstox_client.UserApi(self._live_client)
            response = await self._run_with_retry(
                live_user_api.get_user_fund_margin, _API_VERSION, segment="SEC"
            )
            positions = await self.get_positions()

            equity = response.data.equity if response and response.data else None

            available_cash = 0.0
            total_value    = 0.0

            if equity:
                available_cash = float(equity.available_margin) if equity.available_margin else 0.0
                used_margin    = float(equity.used_margin)       if equity.used_margin       else 0.0
                total_value    = available_cash + used_margin

            day_pnl     = sum(p.unrealized_pnl for p in positions)
            day_pnl_pct = (day_pnl / total_value * 100) if total_value > 0 else 0.0

            latency = (time.monotonic() - start) * 1000
            logger.info(
                "Portfolio state: total=%.2f cash=%.2f positions=%d latency=%.0fms",
                total_value, available_cash, len(positions), latency
            )
            return PortfolioState(
                total_value=round(total_value, 2),
                cash=round(available_cash, 2),
                positions=positions,
                day_pnl=round(day_pnl, 2),
                day_pnl_pct=round(day_pnl_pct, 3)
            )

        except Exception as e:
            logger.error("Failed to fetch portfolio state: %s", str(e))
            return PortfolioState(
                total_value=0.0,
                cash=0.0,
                positions=[],
                day_pnl=0.0,
                day_pnl_pct=0.0
            )

    # ─────────────────────────────────────────────────────────────────────────
    # LIVE QUOTE — not available in sandbox, live only
    # ─────────────────────────────────────────────────────────────────────────

    async def get_live_quote(self, ticker: str) -> dict:
        """
        Get LTP for a ticker.
        SANDBOX: returns zeros — market quote API not available in sandbox.
        LIVE: calls MarketQuoteV3Api.get_ltp.
        """
        _empty = {"ticker": ticker, "bid": 0.0, "ask": 0.0, "last": 0.0, "volume": 0}

        if self._sandbox:
            logger.debug(
                "get_live_quote: sandbox mode — returning zero quote for %s "
                "(market quote API not available in sandbox)", ticker
            )
            return _empty

        # Live mode
        start = time.monotonic()
        live_quote_api = upstox_client.MarketQuoteV3Api(self._live_client)
        try:
            response = await self._run_with_retry(
                live_quote_api.get_ltp,
                instrument_key=ticker
            )
            data = response.data if response and response.data else {}

            quote_data = {}
            if isinstance(data, dict):
                quote_data = data.get(ticker, {})
            elif hasattr(data, ticker.replace("|", "_")):
                attr_key = ticker.replace("|", "_").replace("-", "_")
                quote_data = getattr(data, attr_key, {}) or {}

            ltp = 0.0
            if isinstance(quote_data, dict):
                ltp = float(quote_data.get("last_price", 0))
            elif hasattr(quote_data, "last_price"):
                ltp = float(quote_data.last_price or 0)

            latency = (time.monotonic() - start) * 1000
            logger.debug("Live quote: ticker=%s ltp=%.2f latency=%.0fms", ticker, ltp, latency)
            return {"ticker": ticker, "bid": ltp, "ask": ltp, "last": ltp, "volume": 0}

        except Exception as e:
            logger.error("Failed to get live quote for %s: %s", ticker, str(e))
            return _empty

    # ─────────────────────────────────────────────────────────────────────────
    # MARKET STATUS — not available in sandbox, uses IST time fallback
    # ─────────────────────────────────────────────────────────────────────────

    async def is_market_open(self) -> bool:
        """
        Check if NSE market is open.
        SANDBOX: uses IST time-based check (market status API not in sandbox).
        LIVE: calls GET /v2/market/status/NSE via httpx, falls back to IST check.
        """
        ist = pytz.timezone("Asia/Kolkata")
        now = datetime.now(ist)

        def _ist_time_check() -> bool:
            if now.weekday() >= 5:
                return False
            open_time  = now.replace(hour=9,  minute=15, second=0, microsecond=0)
            close_time = now.replace(hour=15, minute=30, second=0, microsecond=0)
            return open_time <= now <= close_time

        if self._sandbox:
            result = _ist_time_check()
            logger.debug(
                "is_market_open: sandbox mode — IST time check result=%s", result
            )
            return result

        # Live mode: try REST API, fall back to IST check
        try:
            url = "https://api.upstox.com/v2/market/status/NSE"
            headers = {
                "Authorization": f"Bearer {self._access_token}",
                "Accept": "application/json"
            }
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(url, headers=headers)
                if response.status_code == 200:
                    data   = response.json().get("data", {})
                    status = data.get("status", "")
                    return status == "NORMAL_OPEN"
        except Exception as e:
            logger.warning(
                "Market status REST call failed: %s. Falling back to IST time check.", str(e)
            )

        return _ist_time_check()

    async def run(self, *args, **kwargs):
        """Satisfies BaseAgent abstract contract. Not used directly."""
        raise NotImplementedError("UpstoxBroker.run() is not called directly.")