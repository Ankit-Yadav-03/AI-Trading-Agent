"""
brokers/base.py — BrokerInterface abstract base class.
All broker interaction must go through this interface.
No agent may import any broker SDK directly.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, UTC
from typing import Optional


@dataclass
class OrderResult:
    order_id: str
    ticker: str
    status: str          # "pending", "filled", "cancelled", "rejected"
    filled_price: Optional[float]
    filled_qty: Optional[int]
    submitted_at: datetime


@dataclass
class Position:
    ticker: str
    qty: int
    avg_entry_price: float
    current_price: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    market_value: float


@dataclass
class PortfolioState:
    total_value: float
    cash: float
    positions: list
    day_pnl: float
    day_pnl_pct: float


class BrokerInterface(ABC):
    """
    Abstract interface for all broker operations.
    All concrete broker implementations must implement every method.
    """

    @abstractmethod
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
        side is 'buy' or 'sell'.

        immediate=False (default): order is recorded as pending and filled
          asynchronously via simulate_pending_fills() on the next monitor tick.
          Used for entry orders — fill only when candle confirms price crossed limit.

        immediate=True: order fills synchronously at limit_price ± slippage.
          Used for exit/close orders — monitor_positions() already confirmed
          the price crossed the level via LTP, so candle re-simulation is redundant.
          Also used for compensation/reversal orders where instant execution is required.
        """
        ...

    @abstractmethod
    async def place_stop_order(
        self,
        ticker: str,
        qty: int,
        side: str,
        stop_price: float
    ) -> OrderResult:
        """Place a stop order for stop-loss management."""
        ...

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an existing order. Returns True if successfully cancelled."""
        ...

    @abstractmethod
    async def get_order_status(self, order_id: str) -> OrderResult:
        """Retrieve current status of an order by ID."""
        ...

    @abstractmethod
    async def get_positions(self) -> list:
        """Return list of all open Position objects."""
        ...

    @abstractmethod
    async def get_portfolio_state(self) -> PortfolioState:
        """Return full portfolio state including cash and positions."""
        ...

    @abstractmethod
    async def get_live_quote(self, ticker: str) -> dict:
        """
        Return live quote for a ticker.
        Returns: {"ticker": str, "bid": float, "ask": float, "last": float, "volume": int}
        """
        ...

    @abstractmethod
    async def is_market_open(self) -> bool:
        """Return True if the market is currently open for trading."""
        ...