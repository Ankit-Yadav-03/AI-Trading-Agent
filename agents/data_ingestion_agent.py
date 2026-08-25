"""
agents/data_ingestion_agent.py — DataIngestionAgent
Fetches OHLCV, fundamentals, news, index, sector data via MarketDataInterface.
No LLM. No SDK imports. Pure data pipeline.
Stores normalized data in SQLite for downstream agents.
"""
import json
import logging
from datetime import datetime, UTC

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from agents.base_agent import BaseAgent
from market_data.base import MarketDataInterface
from market_data.nse_bulk_deals import fetch_bulk_deals
from market_data.nse_oi_pcr import fetch_market_pcr, fetch_stock_oi
from market_data.nse_fii_dii import fetch_fii_dii_flow, FIIDIIFlow
from market_data.nse_delivery import fetch_delivery_data
from models.signal import WatchlistItem

logger = logging.getLogger(__name__)

# How many days of OHLCV to fetch per ticker
OHLCV_LOOKBACK_DAYS = 200


class IngestionResult:
    """Result of one ticker's data ingestion cycle."""
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.ohlcv = None           # pd.DataFrame
        self.fundamentals = None    # FundamentalData
        self.bulk_deals = None      # BulkDealSummary
        self.market_pcr  = None     # MarketPCR  — fetched once, shared across tickers
        self.stock_oi    = None     # StockOIData — per ticker
        self.delivery = None        # DeliveryData
        self.news = []              # list[NewsItem]
        self.index_data = {}        # dict
        self.sector_data = {}       # dict
        self.fii_dii_flow = None    
        self.earnings_proximity = False
        self.errors = {}            # field → error message
        self.success = False


class DataIngestionAgent(BaseAgent):
    """
    Fetches, normalizes, and stores raw market data for all watchlist tickers.
    Receives MarketDataInterface via constructor — never touches yfinance directly.
    Error handling: if any single data source fails, log it, mark unavailable, continue.
    Never crash the cycle on a single data source failure.
    """

    def __init__(self, market_data: MarketDataInterface):
        super().__init__("DataIngestionAgent")
        self._market_data = market_data

    async def run(self, tickers: list[str], session: AsyncSession) -> dict[str, IngestionResult]:
        """
        Run full ingestion cycle for all given tickers.
        Returns dict of ticker → IngestionResult.
        """
        self._log_run_start(f"tickers={tickers}")
        results = {}

        # Fetch market-wide data once (shared across all tickers)
        index_data = {}
        sector_data = {}

        try:
            index_data = await self._market_data.get_market_index_data(days=60)
        except Exception as e:
            logger.warning("Failed to fetch market index data: %s", str(e))

        try:
            sector_data = await self._market_data.get_sector_performance()
        except Exception as e:
            logger.warning("Failed to fetch sector performance: %s", str(e))

        market_pcr = None
        try:
            market_pcr = await fetch_market_pcr()
        except Exception as e:
            logger.warning("Market PCR fetch failed: %s", e)

        fii_dii_flow = None
        try:
            fii_dii_flow = await fetch_fii_dii_flow()
        except Exception as e:
            logger.warning("Failed to fetch FII/DII flow: %s", str(e))

        # Per-ticker ingestion
        for ticker in tickers:
            result = IngestionResult(ticker)
            result.index_data = index_data
            result.sector_data = sector_data
            result.fii_dii_flow = fii_dii_flow

            # OHLCV
            try:
                df = await self._market_data.get_ohlcv(ticker, OHLCV_LOOKBACK_DAYS)
                if df is not None and not df.empty:
                    result.ohlcv = df
                else:
                    result.errors["ohlcv"] = "Empty DataFrame returned"
                    logger.warning("Empty OHLCV for ticker=%s", ticker)
            except Exception as e:
                result.errors["ohlcv"] = str(e)
                logger.error("OHLCV fetch failed for %s: %s", ticker, str(e))

            # Fundamentals
            try:
                fundamentals = await self._market_data.get_fundamentals(ticker)
                result.fundamentals = fundamentals
            except Exception as e:
                result.errors["fundamentals"] = str(e)
                logger.error("Fundamentals fetch failed for %s: %s", ticker, str(e))

            # Bulk deals
            try:
                bulk_deals = await fetch_bulk_deals(ticker)
                result.bulk_deals = bulk_deals
            except Exception as e:
                logger.warning("Bulk deal fetch failed for %s: %s", ticker, e)
                result.bulk_deals = None

            # Stock OI
            try:
                stock_oi = await fetch_stock_oi(ticker)
                result.stock_oi   = stock_oi
                result.market_pcr = market_pcr   # attach shared market PCR to each result
            except Exception as e:
                logger.warning("Stock OI fetch failed for %s: %s", ticker, e)
                result.stock_oi   = None
                result.market_pcr = market_pcr   # still attach market PCR even if stock OI failed

            # Delivery 
            try:
                delivery = await fetch_delivery_data(ticker)
                result.delivery = delivery
            except Exception as e:
                logger.warning("Delivery fetch failed for %s: %s", ticker, e)
                result.delivery = None

            # News (last 24 hours)
            try:
                news = await self._market_data.get_news(ticker, hours=24)
                result.news = news
            except Exception as e:
                result.errors["news"] = str(e)
                logger.warning("News fetch failed for %s: %s", ticker, str(e))

            result.success = "ohlcv" not in result.errors  # OHLCV is minimum requirement
            results[ticker] = result

            logger.info(
                "Ingestion: ticker=%s success=%s ohlcv_rows=%s news_count=%d errors=%s",
                ticker,
                result.success,
                len(result.ohlcv) if result.ohlcv is not None else "N/A",
                len(result.news),
                list(result.errors.keys())
            )

        success_count = sum(1 for r in results.values() if r.success)
        self._log_run_end(
            success=success_count > 0,
            summary=f"{success_count}/{len(tickers)} tickers ingested successfully"
        )
        return results

    async def get_active_watchlist(self, session: AsyncSession) -> list[str]:
        """Return list of active ticker symbols from SQLite watchlist."""
        try:
            result = await session.execute(
                select(WatchlistItem).where(WatchlistItem.active == 1)
            )
            items = result.scalars().all()
            tickers = [item.ticker for item in items]
            logger.info("Watchlist: %d active tickers", len(tickers))
            return tickers
        except Exception as e:
            logger.error("Failed to fetch watchlist: %s", str(e))
            return []
