"""
dependencies.py — Dependency injection wiring layer.
All concrete implementations are instantiated once here based on config.
Migration = change BROKER value in .env. Nothing else changes.

BROKER=paper      → PaperBroker  (paper trading, SQLite state, live prices)
BROKER=upstox     → UpstoxBroker (live trading, real orders)
"""
import logging

from config import settings

logger = logging.getLogger(__name__)


def get_broker(market_data):
    """
    Return the configured broker implementation.

    paper mode:
      - Orders: sent to Upstox sandbox for API format validation
      - Prices: fetched from Upstox live API (requires live token)
      - State: persisted in SQLite (cash, positions, P&L carry forward daily)
      - Capital: seeded from PAPER_INITIAL_CAPITAL on first run only

    upstox mode (live trading):
      - Orders: sent to Upstox live API (real money)
      - All APIs available
    """
    if settings.BROKER == "paper":
        from brokers.paper_broker import PaperBroker
        from models.database import AsyncSessionLocal

        if not settings.UPSTOX_SANDBOX_TOKEN:
            raise RuntimeError(
                "UPSTOX_SANDBOX_TOKEN is required for paper trading. "
                "Get it from: account.upstox.com/developer/apps → Sandbox tab → Generate Token. "
                "Then run: python scripts/generate_token.py --sandbox"
            )
        if not settings.UPSTOX_ACCESS_TOKEN:
            raise RuntimeError(
                "UPSTOX_ACCESS_TOKEN is required for live price data in paper trading. "
                "Run: python scripts/generate_token.py"
            )

        return PaperBroker(
            sandbox_token=settings.UPSTOX_SANDBOX_TOKEN,
            live_token=settings.UPSTOX_ACCESS_TOKEN,
            initial_capital=settings.PAPER_INITIAL_CAPITAL,
            session_factory=AsyncSessionLocal,
            data_client=market_data
        )

    if settings.BROKER == "upstox":
        from brokers.upstox_broker import UpstoxBroker

        if not settings.UPSTOX_ACCESS_TOKEN:
            raise RuntimeError(
                "UPSTOX_ACCESS_TOKEN is required for live trading. "
                "Run: python scripts/generate_token.py"
            )

        return UpstoxBroker(
            access_token=settings.UPSTOX_ACCESS_TOKEN,
            sandbox=False
        )

    raise ValueError(
        f"Unknown broker: {settings.BROKER}. "
        f"Valid values: 'paper' (paper trading), 'upstox' (live trading)"
    )


def get_market_data():
    """
    Return the configured market data implementation.
    Always uses Upstox live token for data regardless of broker mode.
    """
    if settings.DATA_SOURCE == "upstox":
        from market_data.upstox_data import UpstoxData

        if not settings.UPSTOX_ACCESS_TOKEN:
            raise RuntimeError(
                "UPSTOX_ACCESS_TOKEN is required for market data. "
                "Run: python scripts/generate_token.py"
            )

        return UpstoxData(
            access_token=settings.UPSTOX_ACCESS_TOKEN,
            news_api_key=settings.NEWS_API_KEY
        )

    raise ValueError(
        f"Unknown data source: {settings.DATA_SOURCE}. "
        f"Valid values: 'upstox'"
    )


def get_calendar():
    """Return the configured market calendar implementation."""
    if settings.MARKET == "india":
        from market_calendar.india_calendar import INCalendar
        return INCalendar()

    raise ValueError(
        f"Unknown market: {settings.MARKET}. "
        f"Valid values: 'india'"
    )


def get_cost_model():
    """Return the configured cost model implementation."""
    if settings.MARKET == "india":
        from cost_model.india_cost_model import IndiaCostModel
        return IndiaCostModel()

    raise ValueError(
        f"Unknown market: {settings.MARKET}. "
        f"Valid values: 'india'"
    )