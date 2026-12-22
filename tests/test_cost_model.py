"""IndiaCostModel: delivery CNC cost, tax and net P&L tests."""
from __future__ import annotations

import math

import pytest

from cost_model.india_cost_model import (
    IndiaCostModel,
    _EXCHANGE_CHARGE_RATE,
    _GST_RATE,
    _LTCG_EXEMPT,
    _SEBI_CHARGE_RATE,
    _STAMP_DUTY_RATE,
    _STCG_RATE,
    _STT_RATE,
)


def test_delivery_only_model_has_no_intraday_mode():
    cm = IndiaCostModel()
    # The model implements delivery (CNC) semantics only: there is no intraday/MIS API.
    assert not hasattr(cm, "calculate_intraday_cost")
    assert "delivery" in (IndiaCostModel.__doc__ or "").lower()
    assert _STT_RATE == 0.001  # delivery sell-side STT


def test_constructor_defaults_and_overrides():
    default = IndiaCostModel(brokerage_per_order=0.0)
    assert default.dp_charge_incl_gst == pytest.approx(13.0 * 1.18)

    custom = IndiaCostModel(dp_charge_per_sell=20.0, brokerage_per_order=15.0)
    assert custom.dp_charge_incl_gst == pytest.approx(20.0 * 1.18)

    with pytest.raises(ValueError):
        IndiaCostModel(dp_charge_per_sell=-1)
    with pytest.raises(ValueError):
        IndiaCostModel(brokerage_per_order=-0.01)


def test_buy_cost_components_exact():
    cm = IndiaCostModel(dp_charge_per_sell=13.0, brokerage_per_order=0.0)
    price, qty = 100.0, 10
    turnover = price * qty  # 1000
    exch = turnover * _EXCHANGE_CHARGE_RATE
    sebi = turnover * _SEBI_CHARGE_RATE
    stamp = turnover * _STAMP_DUTY_RATE
    gst = (exch + sebi) * _GST_RATE
    expected = exch + sebi + stamp + gst

    got = cm.calculate_transaction_cost(price, qty, "buy")
    assert got == pytest.approx(expected, abs=1e-12)
    assert got == pytest.approx(0.18953, abs=1e-8)


def test_sell_cost_components_exact():
    cm = IndiaCostModel(dp_charge_per_sell=13.0, brokerage_per_order=0.0)
    price, qty = 100.0, 10
    turnover = price * qty
    stt = turnover * _STT_RATE
    exch = turnover * _EXCHANGE_CHARGE_RATE
    sebi = turnover * _SEBI_CHARGE_RATE
    dp = 13.0
    gst = (dp + exch + sebi) * _GST_RATE
    expected = stt + exch + sebi + dp + gst

    got = cm.calculate_transaction_cost(price, qty, "sell")
    assert got == pytest.approx(expected, abs=1e-12)
    assert got == pytest.approx(16.37953, abs=1e-8)


def test_brokerage_included_in_gst_and_applied_both_sides():
    cm = IndiaCostModel(dp_charge_per_sell=10.0, brokerage_per_order=20.0)
    price, qty = 50.0, 100
    turnover = price * qty
    exch = turnover * _EXCHANGE_CHARGE_RATE
    sebi = turnover * _SEBI_CHARGE_RATE

    buy = cm.calculate_transaction_cost(price, qty, "buy")
    buy_expected = (
        exch + sebi + turnover * _STAMP_DUTY_RATE + 20.0
        + (20.0 + exch + sebi) * _GST_RATE
    )
    assert buy == pytest.approx(buy_expected)

    sell = cm.calculate_transaction_cost(price, qty, "sell")
    sell_expected = (
        turnover * _STT_RATE + exch + sebi + 10.0 + 20.0
        + (20.0 + 10.0 + exch + sebi) * _GST_RATE
    )
    assert sell == pytest.approx(sell_expected)


def test_buy_and_sell_asymmetry_zero_turnover():
    cm = IndiaCostModel(dp_charge_per_sell=13.0, brokerage_per_order=0.0)
    # Even with zero turnover, the flat DP charge and its GST are charged on sell.
    sell_zero = cm.calculate_transaction_cost(0.0, 0, "sell")
    assert sell_zero == pytest.approx(13.0 * (1 + _GST_RATE))
    assert cm.calculate_transaction_cost(0.0, 0, "buy") == pytest.approx(0.0)
    assert cm.calculate_transaction_cost(100.0, 10, "sell") > cm.calculate_transaction_cost(100.0, 10, "buy")


@pytest.mark.parametrize("profit", [0.0, -1.0, -5000.0])
def test_tax_is_zero_for_non_positive_profit(profit):
    cm = IndiaCostModel()
    assert cm.calculate_tax_on_profit(profit, 10) == 0.0
    assert cm.calculate_tax_on_profit(profit, 1000) == 0.0


@pytest.mark.parametrize(
    "profit,days,expected",
    [
        (100_000.0, 0, 15_000.0),
        (100_000.0, 364, 15_000.0),
        (100_000.0, 365, 0.0),          # LTCG exemption covers first 1 lakh
        (150_000.0, 365, 5_000.0),
        (250_000.0, 500, 15_000.0),
    ],
)
def test_stcg_and_ltcg_tax_rates(profit, days, expected):
    cm = IndiaCostModel()
    assert cm.calculate_tax_on_profit(profit, days) == pytest.approx(expected)
    if days < 365:
        assert cm.calculate_tax_on_profit(profit, days) == pytest.approx(profit * _STCG_RATE)
    else:
        assert cm.calculate_tax_on_profit(profit, days) == pytest.approx(
            max(0.0, profit - _LTCG_EXEMPT) * 0.10
        )


def test_minimum_viable_profit_is_one_and_half_round_trip_cost():
    cm = IndiaCostModel(dp_charge_per_sell=13.0, brokerage_per_order=2.0)
    price, qty = 250.0, 40
    buy = cm.calculate_transaction_cost(price, qty, "buy")
    sell = cm.calculate_transaction_cost(price, qty, "sell")
    assert cm.minimum_viable_profit(price, qty) == pytest.approx((buy + sell) * 1.5)


def test_net_pnl_long_and_short_with_costs_and_tax():
    cm = IndiaCostModel(dp_charge_per_sell=13.0, brokerage_per_order=0.0)
    entry, exit_, qty = 100.0, 120.0, 100
    buy = cm.calculate_transaction_cost(entry, qty, "buy")
    sell = cm.calculate_transaction_cost(exit_, qty, "sell")

    gross_long = (exit_ - entry) * qty
    pre_tax = gross_long - buy - sell
    tax = pre_tax * _STCG_RATE  # holding 30 days
    expected_long = pre_tax - tax
    assert cm.net_pnl(entry, exit_, qty, "long", 30) == pytest.approx(expected_long)

    # Losing long trade pays no tax.
    loss_exit = 80.0
    loss_buy = cm.calculate_transaction_cost(entry, qty, "buy")
    loss_sell = cm.calculate_transaction_cost(loss_exit, qty, "sell")
    expected_loss = (loss_exit - entry) * qty - loss_buy - loss_sell
    assert cm.net_pnl(entry, loss_exit, qty, "long", 30) == pytest.approx(expected_loss)

    gross_short = (entry - loss_exit) * qty
    pre_tax_short = gross_short - loss_buy - loss_sell
    assert cm.net_pnl(entry, loss_exit, qty, "short", 30) == pytest.approx(
        pre_tax_short - pre_tax_short * _STCG_RATE
    )

    # >=365 day holding uses LTCG exemption.
    big_exit = 200.0
    big_sell = cm.calculate_transaction_cost(big_exit, qty, "sell")
    big_pre = (big_exit - entry) * qty - buy - big_sell
    big_tax = max(0.0, big_pre - _LTCG_EXEMPT) * 0.10
    assert cm.net_pnl(entry, big_exit, qty, "long", 365) == pytest.approx(big_pre - big_tax)
    assert math.isfinite(cm.net_pnl(entry, big_exit, qty, "long", 365))
