"""
market_data/base.py — MarketDataInterface abstract base class.
All market data interaction must go through this interface.
No agent may import yfinance, kiteconnect, or any data SDK directly.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, UTC
from typing import Optional
import pandas as pd


@dataclass
class FundamentalData:
    ticker: str
    pe_ratio: Optional[float]
    market_cap: Optional[float]
    revenue_growth: Optional[float]
    profit_margin: Optional[float]
    debt_to_equity: Optional[float]
    sector: Optional[str]
    industry: Optional[str]
    week_52_high: Optional[float]
    week_52_low: Optional[float]


@dataclass
class NewsItem:
    headline: str
    source: str
    published_at: datetime
    url: str
    sentiment_hint: Optional[str]   # "positive", "negative", "neutral", None


class MarketDataInterface(ABC):
    """
    Abstract interface for all market data operations.
    All concrete implementations must implement every method.
    """

    @abstractmethod
    async def get_ohlcv(self, ticker: str, days: int) -> pd.DataFrame:
        """
        Return OHLCV daily data for the past N days.
        DataFrame columns: date, open, high, low, close, volume
        """
        ...

    @abstractmethod
    async def get_fundamentals(self, ticker: str) -> FundamentalData:
        """Return fundamental data for a ticker."""
        ...

    @abstractmethod
    async def get_news(self, ticker: str, hours: int) -> list:
        """Return list of NewsItem for a ticker from the past N hours."""
        ...

    @abstractmethod
    async def get_market_index_data(self, days: int) -> dict:
        """
        Return benchmark index OHLCV data.
        US: SPY, India: NIFTY via ^NSEI
        Returns dict with DataFrame and metadata.
        """
        ...

    @abstractmethod
    async def get_sector_performance(self) -> dict:
        """
        Return sector performance dict.
        Keys: sector name → percentage change (float)
        """
        ...
