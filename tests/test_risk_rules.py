"""Risk rule tests: sizing, stop placement, sector/position limits, blackout."""
from __future__ import annotations

from datetime import date, datetime

import pytest

from cost_model.india_cost_model import IndiaCostModel
from risk import rules
from utils.trading_calendar import (
    is_in_earnings_blackout,
    is_trading_day,
    trading_days_between,
)


class ZeroCostModel:
    """Costless model used to isolate pure risk-rule boundaries."""

    def calculate_transaction_cost(self, price, qty, side):
        return 0.0

    def minimum_viable_profit(self, price, qty):
        return 0.0

    def net_pnl(self, entry, exit, qty, side, holding_days):
        if side == "long":
            return (exit - entry) * qty
        return (entry - exit) * qty


def _validate(**overrides):
    params = dict(
        entry_price=100.0,
        stop_loss=90.0,
        take_profit=130.0,
        direction="long",
        conviction="medium",
        portfolio_value=100_000.0,
        available_cash=100_000.0,
        open_positions_count=0,
        sector_exposure_pct=0.10,
        ticker_sector="IT",
        cost_model=ZeroCostModel(),
        trade_history_count=0,
        trade_history_stats=None,
    )
    params.update(overrides)
    return rules.validate_thesis(**params)


def test_constants_match_configured_limits():
    from config import settings

    assert rules.MAX_OPEN_POSITIONS == settings.MAX_OPEN_POSITIONS == 10
    assert rules.MAX_SECTOR_CONCENTRATION_PCT == settings.MAX_SECTOR_CONCENTRATION == 0.30
    assert rules.MAX_RISK_PER_TRADE_PCT == settings.MAX_PORTFOLIO_RISK_PCT
    assert rules.MIN_RISK_REWARD_RATIO == 1.45
    assert rules.CASH_BUFFER_PCT == 0.10


def test_valid_long_and_short_theses_are_approved():
    long_eval = _validate()
    assert long_eval.approved is True
    assert long_eval.position_size_shares == 100  # 1% of 100k / 10 risk per share
    assert long_eval.position_size_pct == pytest.approx(0.10)
    assert long_eval.risk_reward_ratio == pytest.approx(3.0)
    assert any("KELLY_NOT_APPLIED" in w for w in long_eval.warnings)

    short_eval = _validate(
        direction="short", stop_loss=110.0, take_profit=70.0,
    )
    assert short_eval.approved is True
    assert short_eval.position_size_shares == 100
    assert short_eval.risk_reward_ratio == pytest.approx(3.0)


@pytest.mark.parametrize(
    "overrides,violation_prefix",
    [
        ({"entry_price": 0.0}, "INVALID_PRICES"),
        ({"stop_loss": -1.0}, "INVALID_PRICES"),
        ({"take_profit": 0.0}, "INVALID_PRICES"),
        ({"direction": "long", "stop_loss": 100.0}, "INVALID_STOP_LONG"),
        ({"direction": "long", "stop_loss": 101.0}, "INVALID_STOP_LONG"),
        ({"direction": "long", "take_profit": 100.0}, "INVALID_TARGET_LONG"),
        ({"direction": "short", "stop_loss": 100.0}, "INVALID_STOP_SHORT"),
        ({"direction": "short", "take_profit": 100.0}, "INVALID_TARGET_SHORT"),
    ],
)
def test_invalid_price_and_stop_placement_blocked(overrides, violation_prefix):
    ev = _validate(**overrides)
    assert ev.approved is False
    assert ev.position_size_shares == 0
    assert any(v.startswith(violation_prefix) for v in ev.violations)


def test_conviction_gate_and_exact_medium_boundary():
    low = _validate(conviction="low")
    assert low.approved is False
    assert any(v.startswith("CONVICTION_TOO_LOW") for v in low.violations)

    unknown = _validate(conviction="banana")
    assert unknown.approved is False

    medium = _validate(conviction="medium")
    assert medium.approved is True
    high = _validate(conviction="high")
    assert high.approved is True


def test_open_positions_limit_exact_and_over_boundary():
    below = _validate(open_positions_count=rules.MAX_OPEN_POSITIONS - 1)
    assert below.approved is True

    exact = _validate(open_positions_count=rules.MAX_OPEN_POSITIONS)
    assert exact.approved is False
    assert any(v.startswith("MAX_POSITIONS_REACHED") for v in exact.violations)

    over = _validate(open_positions_count=rules.MAX_OPEN_POSITIONS + 1)
    assert over.approved is False


def test_sector_concentration_exact_and_over_boundary():
    exact = _validate(sector_exposure_pct=rules.MAX_SECTOR_CONCENTRATION_PCT)
    assert exact.approved is True

    over = _validate(sector_exposure_pct=rules.MAX_SECTOR_CONCENTRATION_PCT + 0.0001)
    assert over.approved is False
    assert any(v.startswith("SECTOR_CONCENTRATION") for v in over.violations)


def test_risk_reward_exact_minimum_and_just_below():
    # With zero costs, reward/risk = 14.5/10 = 1.45 exactly.
    exact = _validate(stop_loss=90.0, take_profit=114.5)
    assert exact.risk_reward_ratio == pytest.approx(1.45)
    assert exact.approved is True
    assert not any(v.startswith("RR_TOO_LOW") for v in exact.violations)

    just_below = _validate(stop_loss=90.0, take_profit=114.49)
    assert just_below.approved is False
    assert any(v.startswith("RR_TOO_LOW") for v in just_below.violations)


def test_position_size_hard_cap_at_20_percent():
    # Very tight stop => risk sizing wants 1000 shares (100% of portfolio) -> capped to 20%.
    ev = _validate(stop_loss=99.0, take_profit=130.0, available_cash=500_000.0)
    assert ev.approved is True
    assert ev.position_size_shares == 200  # 20% of 100k / 100
    assert ev.position_size_pct == pytest.approx(0.20)
    assert any("POSITION_CAPPED" in w for w in ev.warnings)

    # Exactly 20% sizing should not trigger the cap warning.
    at_cap = _validate(stop_loss=95.0, take_profit=130.0)
    assert at_cap.position_size_shares == 200
    assert at_cap.position_size_pct == pytest.approx(0.20)
    assert not any("POSITION_CAPPED" in w for w in at_cap.warnings)


def test_cash_buffer_exact_boundary_and_insufficient_cash():
    # 200 shares * 100 = 20,000; with 10% buffer exactly 22,000 required.
    exact = _validate(available_cash=22_000.0, stop_loss=95.0, take_profit=130.0)
    assert exact.approved is True
    assert exact.position_size_shares == 200
    assert not any("POSITION_REDUCED_FOR_CASH" in w for w in exact.warnings)

    one_short = _validate(available_cash=21_999.0, stop_loss=95.0, take_profit=130.0)
    assert one_short.approved is True
    assert one_short.position_size_shares == 199
    assert any("POSITION_REDUCED_FOR_CASH" in w for w in one_short.warnings)

    none_affordable = _validate(available_cash=50.0, stop_loss=95.0, take_profit=130.0)
    assert none_affordable.approved is False
    assert none_affordable.position_size_shares == 0
    assert any(v.startswith("INSUFFICIENT_CASH") for v in none_affordable.violations)


def test_kelly_sizing_after_20_trades_and_negative_kelly_fallback():
    stats = {"win_rate": 0.6, "avg_win_pct": 0.10, "avg_loss_pct": 0.05}
    # kelly = 0.6 - 0.4/2 = 0.4; half = 0.2 capped at MAX_RISK_PER_TRADE_PCT (0.02).
    at_20 = _validate(
        trade_history_count=20,
        trade_history_stats=stats,
        available_cash=200_000.0,
        stop_loss=90.0,
        take_profit=130.0,
    )
    assert at_20.position_size_shares == 200  # 2% of 100k / 10 risk/share
    assert at_20.position_size_pct == pytest.approx(0.20)
    assert not any("KELLY_NOT_APPLIED" in w for w in at_20.warnings)

    negative = _validate(
        trade_history_count=25,
        trade_history_stats={"win_rate": 0.2, "avg_win_pct": 0.05, "avg_loss_pct": 0.10},
    )
    assert negative.position_size_shares == 100  # flat 1%
    assert any("KELLY_NEGATIVE" in w for w in negative.warnings)

    missing_stats = _validate(trade_history_count=25, trade_history_stats=None)
    assert missing_stats.position_size_shares == 100
    assert any("KELLY_NEGATIVE" in w for w in missing_stats.warnings)


def test_real_cost_model_is_integrated_into_rr_and_viability():
    cm = IndiaCostModel(dp_charge_per_sell=13.0, brokerage_per_order=0.0)
    ev = _validate(
        stop_loss=95.0,
        take_profit=120.0,
        cost_model=cm,
        available_cash=100_000.0,
    )
    assert ev.position_size_shares == 200
    assert ev.estimated_transaction_cost > 0
    assert ev.minimum_viable_profit == pytest.approx(
        cm.minimum_viable_profit(100.0, ev.position_size_shares), abs=0.01
    )
    assert ev.net_profit_at_target > 0
    assert ev.approved is True
    # Costs reduce R:R below the costless 25/5 = 5.0.
    assert ev.risk_reward_ratio < 5.0


def test_cost_model_error_is_warning_and_blocks_rr():
    class BrokenCostModel:
        def calculate_transaction_cost(self, *a, **k):
            raise RuntimeError("boom")

    ev = _validate(cost_model=BrokenCostModel())
    assert any("COST_MODEL_ERROR" in w for w in ev.warnings)
    # R:R stays 0 -> RR_TOO_LOW blocks the trade.
    assert ev.approved is False
    assert any(v.startswith("RR_TOO_LOW") for v in ev.violations)


def test_earnings_blackout_helper_boundaries_and_holidays():
    # 2026-01-26 is a Monday NSE holiday (Republic Day).
    assert is_trading_day(date(2026, 1, 26)) is False
    assert is_trading_day(date(2026, 1, 27)) is True
    # Positive means to_date is after from_date; weekends/holidays are skipped.
    assert trading_days_between(date(2026, 7, 31), date(2026, 8, 3)) == 1
    assert trading_days_between(date(2026, 7, 31), date(2026, 7, 31)) == 0
    assert trading_days_between(date(2026, 1, 23), date(2026, 1, 27)) == 1
    assert trading_days_between(date(2026, 8, 3), date(2026, 7, 31)) == -1

    earnings = date(2026, 9, 7)  # Monday
    # Count from earnings to today: 5 trading days = Sep 8,9,10,11,14.
    assert trading_days_between(earnings, date(2026, 9, 14)) == 5
    assert trading_days_between(earnings, date(2026, 9, 15)) == 6
    assert is_in_earnings_blackout(earnings, date(2026, 9, 14)) is True
    assert is_in_earnings_blackout(earnings, date(2026, 9, 15)) is False

    # Symmetric pre-earnings side: Aug 31 -> Sep 7 is 5 trading days, Aug 28 -> 6.
    assert trading_days_between(earnings, date(2026, 8, 31)) == -5
    assert trading_days_between(earnings, date(2026, 8, 28)) == -6
    assert is_in_earnings_blackout(earnings, date(2026, 8, 31)) is True
    assert is_in_earnings_blackout(earnings, date(2026, 8, 28)) is False
    assert is_in_earnings_blackout(earnings, earnings) is True
    # Accepts datetime objects as well as dates.
    assert is_in_earnings_blackout(datetime(2026, 9, 7), datetime(2026, 9, 14)) is True
    # Custom window is respected.
    assert is_in_earnings_blackout(earnings, date(2026, 9, 15), window=6) is True
    assert is_in_earnings_blackout(earnings, date(2026, 9, 15), window=5) is False
