"""Broker tests: Upstox request building/error handling plus Zerodha stub."""
from __future__ import annotations

import asyncio as real_asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from upstox_client.rest import ApiException

import brokers.upstox_broker as upstox_module
from brokers.base import OrderResult, PortfolioState, Position
from brokers.upstox_broker import UpstoxBroker, _build_configuration
from brokers.zerodha_broker import ZerodhaBroker, _NOT_IMPLEMENTED_MSG


class FakeOrderApi:
    def __init__(self, response=None, exc=None, calls=None):
        self.response = response
        self.exc = exc
        self.calls = calls if calls is not None else []

    def place_order(self, body, *args, **kwargs):
        self.calls.append(("place_order", body, args, kwargs))
        if self.exc:
            raise self.exc
        return self.response

    def cancel_order(self, order_id, *args, **kwargs):
        self.calls.append(("cancel_order", order_id, args, kwargs))
        if self.exc:
            raise self.exc
        return SimpleNamespace(data=SimpleNamespace(order_id="CANCELLED"))

    def get_order_details(self, order_id, version, *args, **kwargs):
        self.calls.append(("get_order_details", order_id, version, args, kwargs))
        if self.exc:
            raise self.exc
        return self.response


@pytest.fixture
def broker():
    return UpstoxBroker("test-access-token", sandbox=True)


@pytest.fixture
def live_broker():
    return UpstoxBroker("live-access-token", sandbox=False)


def test_upstox_configuration_sandbox_flag():
    cfg_sandbox = _build_configuration(True, "tok")
    assert cfg_sandbox.sandbox is True
    assert cfg_sandbox.host == "https://api-sandbox.upstox.com"
    assert cfg_sandbox.order_host == "https://api-sandbox.upstox.com"
    assert cfg_sandbox.access_token == "tok"
    # The SDK caches its first Configuration globally; live mode must not inherit sandbox.
    cfg_live = _build_configuration(False, "tok2")
    assert cfg_live.sandbox is False
    assert cfg_live.host == "https://api.upstox.com"
    assert cfg_live.order_host == "https://api-hft.upstox.com"
    assert cfg_live.access_token == "tok2"


def test_upstox_parse_order_status_and_sandbox_defaults(broker):
    mapping = {
        "open": "pending",
        "COMPLETE": "filled",
        "cancelled": "cancelled",
        "rejected": "rejected",
        "validation pending": "pending",
        "something_else": "pending",
    }
    for raw, expected in mapping.items():
        assert broker._parse_order_status(raw) == expected


async def test_upstox_sandbox_read_methods_return_safe_defaults(broker):
    assert await broker.get_positions() == []
    state = await broker.get_portfolio_state()
    assert isinstance(state, PortfolioState)
    assert state.total_value == 0.0 and state.cash == 0.0 and state.positions == []
    quote = await broker.get_live_quote("NSE_EQ|INE009A01021")
    assert quote == {
        "ticker": "NSE_EQ|INE009A01021", "bid": 0.0, "ask": 0.0, "last": 0.0, "volume": 0,
    }
    status = await broker.get_order_status("ORDER1")
    assert status.order_id == "ORDER1"
    assert status.status == "pending"
    with pytest.raises(NotImplementedError):
        await broker.run()


async def test_upstox_place_limit_order_builds_request_and_returns_pending(broker, monkeypatch):
    calls = []
    fake = FakeOrderApi(
        response=SimpleNamespace(data=SimpleNamespace(order_id="ORD-123")),
        calls=calls,
    )
    broker._order_api_v3 = fake

    result = await broker.place_limit_order(
        "NSE_EQ|INE009A01021", 25, "buy", 123.456, time_in_force="day"
    )

    assert isinstance(result, OrderResult)
    assert result.order_id == "ORD-123"
    assert result.ticker == "NSE_EQ|INE009A01021"
    assert result.status == "pending"
    assert result.filled_price is None
    assert result.filled_qty is None
    assert result.submitted_at is not None

    assert len(calls) == 1
    name, body, args, kwargs = calls[0]
    assert name == "place_order"
    d = body.to_dict()
    assert d["quantity"] == 25
    assert d["product"] == "D"
    assert d["validity"] == "DAY"
    assert d["price"] == pytest.approx(123.46)
    assert d["instrument_token"] == "NSE_EQ|INE009A01021"
    assert d["order_type"] == "LIMIT"
    assert d["transaction_type"] == "BUY"
    assert d["disclosed_quantity"] == 0
    assert d["trigger_price"] == 0.0
    assert d["is_amo"] is False
    assert d["slice"] is False
    assert args == () and kwargs == {}

    # Sell side maps to SELL and response without data yields "unknown".
    broker._order_api_v3 = FakeOrderApi(response=SimpleNamespace(data=None), calls=calls)
    res_sell = await broker.place_limit_order("NSE_EQ|X", 5, "SELL", 10.0)
    assert res_sell.order_id == "unknown"
    assert calls[-1][3] == {}
    assert calls[-1][1].to_dict()["transaction_type"] == "SELL"
    assert calls[-1][1].to_dict()["price"] == 10.0


async def test_upstox_place_stop_order_builds_sl_m_request(broker):
    calls = []
    broker._order_api_v3 = FakeOrderApi(
        response=SimpleNamespace(data=SimpleNamespace(order_id="STOP-1")), calls=calls
    )
    result = await broker.place_stop_order("NSE_EQ|X", 15, "sell", 98.765)
    assert result.order_id == "STOP-1"
    assert result.status == "pending"
    d = calls[0][1].to_dict()
    assert d["quantity"] == 15
    assert d["product"] == "D"
    assert d["validity"] == "DAY"
    assert d["price"] == 0.0
    assert d["order_type"] == "SL-M"
    assert d["transaction_type"] == "SELL"
    assert d["trigger_price"] == pytest.approx(98.77)
    assert d["instrument_token"] == "NSE_EQ|X"


async def test_upstox_cancel_order_success_and_failure(broker, monkeypatch):
    broker._order_api_v3 = FakeOrderApi()
    assert await broker.cancel_order("ORD-1") is True

    async def no_sleep(_):
        return None

    monkeypatch.setattr(
        upstox_module,
        "asyncio",
        SimpleNamespace(to_thread=real_asyncio.to_thread, sleep=no_sleep),
    )
    broker._order_api_v3 = FakeOrderApi(exc=RuntimeError("cancel failed"))
    assert await broker.cancel_order("ORD-2") is False


async def test_upstox_run_with_retry_backoff_success_and_exhaustion(broker, monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(
        upstox_module,
        "asyncio",
        SimpleNamespace(to_thread=real_asyncio.to_thread, sleep=fake_sleep),
    )

    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ApiException(status=503, reason="unavailable")
        return "ok"

    assert await broker._run_with_retry(flaky) == "ok"
    assert attempts["n"] == 3
    assert sleeps == [1.0, 2.0]

    def always_fail(*args, **kwargs):
        raise ValueError("bad request")

    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        await broker._run_with_retry(always_fail,"x")
    assert sleeps[-3:] == [1.0, 2.0, 4.0]


async def test_upstox_order_errors_propagate_after_retries(broker, monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(
        upstox_module,
        "asyncio",
        SimpleNamespace(to_thread=real_asyncio.to_thread, sleep=fake_sleep),
    )
    broker._order_api_v3 = FakeOrderApi(exc=ApiException(status=500, reason="broker down"))
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        await broker.place_limit_order("NSE_EQ|X", 1, "buy", 10.0)
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        await broker.place_stop_order("NSE_EQ|X", 1, "sell", 9.0)
    assert len(sleeps) == 6


async def test_upstox_live_get_order_status_maps_fill(live_broker, monkeypatch):
    calls = []
    fake = FakeOrderApi(
        response=SimpleNamespace(data=SimpleNamespace(
            status="complete",
            average_price=101.5,
            filled_quantity=10,
            instrument_token="NSE_EQ|X",
        )),
        calls=calls,
    )
    monkeypatch.setattr(upstox_module.upstox_client, "OrderApi", lambda client: fake)
    result = await live_broker.get_order_status("ORD-LIVE")
    assert result.status == "filled"
    assert result.filled_price == pytest.approx(101.5)
    assert result.filled_qty == 10
    assert result.ticker == "NSE_EQ|X"
    assert calls[0][1] == "ORD-LIVE"
    assert calls[0][2] == "2.0"


async def test_upstox_live_get_positions_and_portfolio_state(live_broker, monkeypatch):
    class FakePortfolioApi:
        def __init__(self, client):
            pass

        def get_positions(self, version, *args, **kwargs):
            return SimpleNamespace(data=[
                SimpleNamespace(
                    instrument_token="NSE_EQ|A", net_quantity=10,
                    average_price=100.0, last_price=110.0, unrealised_profit=100.0,
                ),
                SimpleNamespace(
                    instrument_token="NSE_EQ|B", net_quantity=0,
                    average_price=50.0, last_price=50.0, unrealised_profit=0.0,
                ),
            ])

    monkeypatch.setattr(upstox_module.upstox_client, "PortfolioApi", FakePortfolioApi)
    positions = await live_broker.get_positions()
    assert len(positions) == 1
    p = positions[0]
    assert p.ticker == "NSE_EQ|A"
    assert p.qty == 10
    assert p.avg_entry_price == pytest.approx(100.0)
    assert p.current_price == pytest.approx(110.0)
    assert p.unrealized_pnl == pytest.approx(100.0)
    assert p.unrealized_pnl_pct == pytest.approx(10.0)
    assert p.market_value == pytest.approx(1100.0)

    class FakeUserApi:
        def __init__(self, client):
            pass

        def get_user_fund_margin(self, version, segment=None, *args, **kwargs):
            assert segment == "SEC"
            return SimpleNamespace(data=SimpleNamespace(
                equity=SimpleNamespace(available_margin=5000.0, used_margin=1500.0)
            ))

    monkeypatch.setattr(upstox_module.upstox_client, "UserApi", FakeUserApi)

    async def fake_positions():
        return [Position("NSE_EQ|A", 10, 100.0, 110.0, 100.0, 10.0, 1100.0)]

    monkeypatch.setattr(live_broker, "get_positions", fake_positions)
    state = await live_broker.get_portfolio_state()
    assert state.total_value == pytest.approx(6500.0)
    assert state.cash == pytest.approx(5000.0)
    assert state.day_pnl == pytest.approx(100.0)
    assert state.day_pnl_pct == pytest.approx(100.0 / 6500.0 * 100, abs=0.01)
    assert len(state.positions) == 1


async def test_upstox_live_get_live_quote_dict_and_error_fallback(live_broker, monkeypatch):
    class FakeQuoteApi:
        def __init__(self, client):
            pass

        def get_ltp(self, instrument_key=None, *args, **kwargs):
            return SimpleNamespace(data={instrument_key: {"last_price": 250.25}})

    monkeypatch.setattr(upstox_module.upstox_client, "MarketQuoteV3Api", FakeQuoteApi)
    quote = await live_broker.get_live_quote("NSE_EQ|X")
    assert quote == {"ticker": "NSE_EQ|X", "bid": 250.25, "ask": 250.25, "last": 250.25, "volume": 0}

    class BrokenQuoteApi:
        def __init__(self, client):
            pass

        def get_ltp(self, **kwargs):
            raise RuntimeError("quote failed")

    monkeypatch.setattr(upstox_module.upstox_client, "MarketQuoteV3Api", BrokenQuoteApi)
    quote2 = await live_broker.get_live_quote("NSE_EQ|X")
    assert quote2["last"] == 0.0 and quote2["bid"] == 0.0


async def test_upstox_is_market_open_uses_http_status_and_auth_header(live_broker):
    with respx.mock(base_url="https://api.upstox.com", assert_all_called=True) as mock:
        route = mock.get("/v2/market/status/NSE").mock(
            return_value=httpx.Response(200, json={"data": {"status": "NORMAL_OPEN"}})
        )
        assert await live_broker.is_market_open() is True
        request = route.calls.last.request
        assert request.headers["Authorization"] == "Bearer live-access-token"
        assert request.headers["Accept"] == "application/json"

    with respx.mock(base_url="https://api.upstox.com") as mock:
        mock.get("/v2/market/status/NSE").mock(
            return_value=httpx.Response(200, json={"data": {"status": "CLOSED"}})
        )
        assert await live_broker.is_market_open() is False


async def test_upstox_is_market_open_falls_back_on_http_error(live_broker):
    with respx.mock(base_url="https://api.upstox.com") as mock:
        mock.get("/v2/market/status/NSE").mock(return_value=httpx.Response(500))
        result = await live_broker.is_market_open()
    assert isinstance(result, bool)

    with respx.mock(base_url="https://api.upstox.com") as mock:
        mock.get("/v2/market/status/NSE").mock(side_effect=httpx.ConnectError("down"))
        result2 = await live_broker.is_market_open()
    assert isinstance(result2, bool)


def test_zerodha_constructor_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="not yet implemented"):
        ZerodhaBroker("key", "token")


@pytest.mark.parametrize(
    "method,args",
    [
        ("place_limit_order", ("NSE_EQ|X", 1, "buy", 10.0, "day")),
        ("place_limit_order", ("NSE_EQ|X", 1, "buy", 10.0)),
        ("place_stop_order", ("NSE_EQ|X", 1, "sell", 9.0)),
        ("cancel_order", ("ORDER1",)),
        ("get_order_status", ("ORDER1",)),
        ("get_positions", ()),
        ("get_portfolio_state", ()),
        ("get_live_quote", ("NSE_EQ|X",)),
        ("is_market_open", ()),
    ],
)
async def test_zerodha_methods_raise_not_implemented(method, args):
    obj = object.__new__(ZerodhaBroker)
    with pytest.raises(NotImplementedError, match="not yet implemented"):
        await getattr(obj, method)(*args)
    assert "not yet implemented" in _NOT_IMPLEMENTED_MSG
