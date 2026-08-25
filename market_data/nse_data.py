"""
market_data/nse_data.py — NSEData stub.
All methods raise NotImplementedError until migration phase.
"""
from market_data.base import MarketDataInterface

_NOT_IMPLEMENTED_MSG = (
    "NSEData not yet implemented. "
    "Switch DATA_SOURCE=nse in .env only after implementation is complete."
)


class NSEData(MarketDataInterface):
    """
    Stub data source for NSE (National Stock Exchange of India).
    Implement all methods when migrating to Indian markets using kiteconnect.
    """

    def __init__(self, api_key: str):
        # kiteconnect imported here only — never outside market_data/
        # from kiteconnect import KiteConnect
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_ohlcv(self, ticker, days):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_fundamentals(self, ticker):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_news(self, ticker, hours):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_market_index_data(self, days):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_sector_performance(self):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)
