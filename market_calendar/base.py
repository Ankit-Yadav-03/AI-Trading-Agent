"""
calendar/base.py — MarketCalendarInterface abstract base class.
All market calendar logic must go through this interface.
"""
from abc import ABC, abstractmethod
from datetime import datetime, UTC, date


class MarketCalendarInterface(ABC):
    """
    Abstract interface for market calendar operations.
    All concrete implementations must implement every method.
    """

    @abstractmethod
    def is_market_open_now(self) -> bool:
        """Return True if the market is currently open."""
        ...

    @abstractmethod
    def is_trading_day(self, d: date) -> bool:
        """Return True if the given date is a valid trading day."""
        ...

    @abstractmethod
    def market_open_time(self) -> datetime:
        """Return today's market open as a timezone-aware datetime."""
        ...

    @abstractmethod
    def market_close_time(self) -> datetime:
        """Return today's market close as a timezone-aware datetime."""
        ...

    @abstractmethod
    def minutes_to_open(self) -> int:
        """Return minutes until market opens. 0 if already open."""
        ...

    @abstractmethod
    def minutes_to_close(self) -> int:
        """Return minutes until market closes. 0 if already closed."""
        ...

    @abstractmethod
    def get_trading_timezone(self) -> str:
        """Return timezone string: 'America/New_York' for US, 'Asia/Kolkata' for India."""
        ...

    @abstractmethod
    def get_upcoming_high_impact_events(self, days_ahead: int) -> list:
        """
        Return list of upcoming high-impact events within the next N days.
        Each event: {"name": str, "date": date, "impact": str}
        US: Fed meetings, CPI, NFP
        India: RBI meetings, Union Budget, quarterly results season start
        """
        ...
