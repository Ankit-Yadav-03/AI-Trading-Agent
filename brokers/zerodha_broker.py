"""
brokers/zerodha_broker.py — ZerodhaBroker stub.
All methods raise NotImplementedError until migration phase.
Activate by setting BROKER=zerodha in .env and implementing all methods.
"""
from brokers.base import BrokerInterface, OrderResult, Position, PortfolioState

_NOT_IMPLEMENTED_MSG = (
    "ZerodhaBroker not yet implemented. "
    "Switch BROKER=zerodha in .env only after implementation is complete."
)


class ZerodhaBroker(BrokerInterface):
    """
    Stub broker for Zerodha Kite Connect.
    Implement all methods when migrating to Indian markets.
    """

    def __init__(self, api_key: str, access_token: str):
        # kiteconnect imported here only — never outside brokers/
        # from kiteconnect import KiteConnect
        # self._kite = KiteConnect(api_key=api_key)
        # self._kite.set_access_token(access_token)
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def place_limit_order(self, ticker, qty, side, limit_price, time_in_force="day"):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def place_stop_order(self, ticker, qty, side, stop_price):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def cancel_order(self, order_id):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_order_status(self, order_id):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_positions(self):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_portfolio_state(self):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def get_live_quote(self, ticker):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    async def is_market_open(self):
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)
