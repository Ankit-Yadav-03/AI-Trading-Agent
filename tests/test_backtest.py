"""Backtest engine, signal, cost/slippage, and fold-isolation tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import (
    Params,
    composite_index,
    composite_regime,
    data_quality_report,
    entry_fill_cost,
    exit_fill_cost,
    position_qty,
    price_signal_level,
    run_portfolio,
    simulate_ticker,
)
from backtest.run_t21 import fmt, make_folds, print_fold_table
from backtest.signals import signal_a_ema_cross
from backtest.stats import (
    bootstrap_mean_ci,
    cluster_bootstrap_mean_ci,
    equity_metrics,
    trade_metrics,
    window_max_drawdown,
)
from cost_model.india_cost_model import IndiaCostModel


def make_df(rows):
    """rows: list of (date, open, high, low, close, atr_14)."""
    return pd.DataFrame({
        "date": pd.to_datetime([r[0] for r in rows]),
        "open": [r[1] for r in rows],
        "high": [r[2] for r in rows],
        "low": [r[3] for r in rows],
        "close": [r[4] for r in rows],
        "atr_14": [r[5] for r in rows],
    })


def params(**overrides):
    base = dict(capital=100_000.0, slippage=0.0)
    base.update(overrides)
    return Params(**base)


def test_entry_is_next_open_not_signal_close():
    df = make_df([
        ("2026-01-01", 90, 105, 80, 100, 5),   # signal day t
        ("2026-01-02", 110, 130, 105, 120, 5), # entry day t+1
        ("2026-01-05", 115, 140, 110, 130, 5),
    ])
    signal = pd.Series([True, False, False])
    trades, censored = simulate_ticker(df, signal, "TEST", params())

    assert censored == 0
    assert len(trades) == 1
    t = trades[0]
    # Entry uses day t+1 open (110), not day t close (100).
    assert t["signal_date"] == pd.Timestamp("2026-01-01")
    assert t["entry_date"] == pd.Timestamp("2026-01-02")
    assert t["entry_raw"] == pytest.approx(110.0)
    # Stop/target are anchored on entry and day-t ATR: 110 - 2*5 = 100, 110 + 3.6*5 = 128.
    assert t["risk_per_share"] == pytest.approx(10.0)
    assert t["exit_raw"] == pytest.approx(128.0)
    assert t["reason"] == "target"
    assert t["exit_date"] == pd.Timestamp("2026-01-02")


def test_zero_atr_signal_and_signal_on_last_bar_are_skipped():
    df = make_df([
        ("2026-01-01", 90, 105, 80, 100, 5),
        ("2026-01-02", 110, 130, 105, 120, 0),  # zero ATR on signal day (next bar exists)
        ("2026-01-05", 115, 125, 110, 120, 5),  # last bar: no next open to enter
    ])
    trades, censored = simulate_ticker(df, pd.Series([False, True, True]), "TEST", params())
    assert trades == []
    assert censored == 0


def test_standalone_signal_on_final_row_is_skipped():
    df = make_df([("2026-01-01", 90, 105, 80, 100, 5)])
    trades, censored = simulate_ticker(df, pd.Series([True]), "TEST", params())
    assert trades == []
    assert censored == 0


def test_stop_checked_before_target_when_same_bar_touches_both():
    df = make_df([
        ("2026-01-01", 90, 105, 80, 100, 10),
        ("2026-01-02", 100, 150, 70, 120, 10),  # touches stop (80) and target (136)
    ])
    trades, _ = simulate_ticker(df, pd.Series([True, False]), "TEST", params())
    assert len(trades) == 1
    assert trades[0]["reason"] == "stop"
    assert trades[0]["exit_raw"] == pytest.approx(80.0)
    assert trades[0]["exit_date"] == pd.Timestamp("2026-01-02")


def test_gap_through_stop_fills_at_open():
    df = make_df([
        ("2026-01-01", 90, 105, 80, 100, 10),
        ("2026-01-02", 100, 110, 90, 105, 10),   # entry, no exit
        ("2026-01-05", 70, 75, 65, 72, 10),      # opens below stop=80
    ])
    trades, _ = simulate_ticker(df, pd.Series([True, False, False]), "TEST", params())
    assert len(trades) == 1
    assert trades[0]["reason"] == "stop_gap"
    assert trades[0]["exit_raw"] == pytest.approx(70.0)


def test_favourable_gap_through_target_fills_at_open():
    df = make_df([
        ("2026-01-01", 90, 105, 80, 100, 10),
        ("2026-01-02", 100, 110, 90, 105, 10),
        ("2026-01-05", 145, 150, 140, 148, 10),  # target=136, opens above
    ])
    trades, _ = simulate_ticker(df, pd.Series([True, False, False]), "TEST", params())
    assert len(trades) == 1
    assert trades[0]["reason"] == "target_gap"
    assert trades[0]["exit_raw"] == pytest.approx(145.0)


def test_time_exit_and_censored_trade_counting():
    df = make_df([
        ("2026-01-01", 90, 105, 80, 100, 10),
        ("2026-01-02", 100, 110, 90, 105, 10),
        ("2026-01-05", 102, 108, 92, 104, 10),
    ])
    p = params(max_hold=1)
    trades, _ = simulate_ticker(df, pd.Series([True, False, False]), "TEST", p)
    assert len(trades) == 1
    assert trades[0]["reason"] == "time"
    assert trades[0]["exit_raw"] == pytest.approx(104.0)
    assert trades[0]["exit_date"] == pd.Timestamp("2026-01-05")

    # With max_hold=5, data ends before exit -> censored.
    trades2, censored = simulate_ticker(
        df, pd.Series([True, False, False]), "TEST", params(max_hold=5)
    )
    assert trades2 == []
    assert censored == 1


def test_busy_until_prevents_overlapping_trades():
    df = make_df([
        ("2026-01-01", 90, 105, 80, 100, 10),
        ("2026-01-02", 100, 110, 90, 105, 10),  # trade 1 entry (index 1)
        ("2026-01-05", 102, 108, 92, 104, 10),  # trade 1 time exit (index 2)
        ("2026-01-06", 104, 150, 100, 140, 10),
        ("2026-01-07", 140, 150, 130, 145, 10), # trade 2 entry (index 4)
        ("2026-01-08", 140, 145, 130, 142, 10), # trade 2 time exit (index 5)
    ])
    # signal[1] (index 1) would enter at index 2 -> blocked because busy_until=2.
    sig = pd.Series([True, True, False, True, False, False])
    trades, _ = simulate_ticker(df, sig, "TEST", params(max_hold=1))
    assert [t["signal_date"] for t in trades] == [
        pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-06")
    ]
    assert [t["entry_date"] for t in trades] == [
        pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-07")
    ]
    # Both trades are non-overlapping: trade 2 entry is after trade 1 exit.
    assert trades[1]["entry_date"] > trades[0]["exit_date"]


def test_position_qty_risk_and_cap_and_minimum_one_share():
    p = params()
    assert position_qty(100.0, 10.0, 100_000.0, p) == 100  # 1% risk
    assert position_qty(100.0, 1.0, 100_000.0, p) == 200   # capped at 20% value
    assert position_qty(1_000_000.0, 10_000.0, 100_000.0, p) == 1  # never below 1


def test_entry_exit_fills_apply_slippage_and_costs():
    cm = IndiaCostModel(dp_charge_per_sell=10.0, brokerage_per_order=5.0)
    p = params(slippage=0.001)
    efill, ecost = entry_fill_cost(100.0, 100, cm, p)
    assert efill == pytest.approx(100.1)
    assert ecost == pytest.approx(cm.calculate_transaction_cost(100.1, 100, "buy"))
    xfill, xcost = exit_fill_cost(120.0, 100, cm, p)
    assert xfill == pytest.approx(120.0 * 0.999)
    assert xcost == pytest.approx(cm.calculate_transaction_cost(xfill, 100, "sell"))
    assert xcost > ecost


def test_price_signal_level_deducts_real_costs_and_slippage():
    raw = pd.DataFrame([{
        "ticker": "TCS",
        "signal_date": pd.Timestamp("2026-01-01"),
        "entry_date": pd.Timestamp("2026-01-02"),
        "exit_date": pd.Timestamp("2026-01-09"),
        "entry_raw": 100.0,
        "exit_raw": 120.0,
        "risk_per_share": 5.0,
        "reason": "target",
        "hold_days": 5,
    }])
    cm = IndiaCostModel(dp_charge_per_sell=10.0, brokerage_per_order=5.0)
    p = params(slippage=0.001)
    priced = price_signal_level(raw, cm, p)
    row = priced.iloc[0]

    qty = 200
    efill = 100.0 * (1 + 0.001)
    xfill = 120.0 * (1 - 0.001)
    ecost = cm.calculate_transaction_cost(efill, qty, "buy")
    xcost = cm.calculate_transaction_cost(xfill, qty, "sell")
    expected_net = (xfill - efill) * qty - ecost - xcost

    assert row["qty"] == qty
    assert row["gross_pnl"] == pytest.approx((120.0 - 100.0) * qty)
    assert row["net_pnl"] == pytest.approx(expected_net)
    assert row["net_pnl"] < row["gross_pnl"]
    assert row["friction"] == pytest.approx(row["gross_pnl"] - row["net_pnl"])
    assert row["friction"] > 0
    assert row["dp_share"] == pytest.approx(10.0 * 1.18)
    assert row["r_net"] == pytest.approx(expected_net / (qty * 5.0))
    assert row["risk_pct_actual"] == pytest.approx(qty * 5.0 / p.capital)


def test_run_portfolio_applies_costs_to_cash_equity_and_traded():
    raw = pd.DataFrame([{
        "ticker": "TCS",
        "signal_date": pd.Timestamp("2026-01-01"),
        "entry_date": pd.Timestamp("2026-01-02"),
        "exit_date": pd.Timestamp("2026-01-05"),
        "entry_raw": 100.0,
        "exit_raw": 110.0,
        "risk_per_share": 5.0,
        "reason": "target",
        "hold_days": 1,
    }])
    dates = pd.to_datetime(["2026-01-02", "2026-01-05"])
    closes = {"TCS": pd.Series([100.0, 110.0], index=dates)}
    cm = IndiaCostModel(dp_charge_per_sell=10.0, brokerage_per_order=5.0)
    p = params(slippage=0.001)

    closed, curve, traded = run_portfolio(raw, closes, {"TCS": "IT"}, cm, p)
    assert len(closed) == 1
    assert list(curve.index) == list(dates)
    assert len(curve) == 2
    qty = int(closed.iloc[0]["qty"])
    efill = 100.0 * 1.001
    xfill = 110.0 * 0.999
    ecost = cm.calculate_transaction_cost(efill, qty, "buy")
    xcost = cm.calculate_transaction_cost(xfill, qty, "sell")
    expected_net = (xfill - efill) * qty - ecost - xcost
    assert closed.iloc[0]["net_pnl"] == pytest.approx(expected_net)
    assert curve.iloc[-1] == pytest.approx(p.capital + expected_net)
    assert traded == pytest.approx(qty * efill + qty * xfill)
    assert closed.iloc[0]["r_net"] == pytest.approx(expected_net / (qty * 5.0))


def test_run_portfolio_respects_position_sector_and_cash_limits():
    # Two same-sector signals on same day, max_per_sector=1, max_positions=1.
    rows = []
    for ticker in ["A", "B"]:
        rows.append({
            "ticker": ticker,
            "signal_date": pd.Timestamp("2026-01-01"),
            "entry_date": pd.Timestamp("2026-01-02"),
            "exit_date": pd.Timestamp("2026-01-05"),
            "entry_raw": 100.0,
            "exit_raw": 110.0,
            "risk_per_share": 5.0,
            "reason": "target",
            "hold_days": 1,
        })
    raw = pd.DataFrame(rows)
    dates = pd.to_datetime(["2026-01-02", "2026-01-05"])
    closes = {
        "A": pd.Series([100.0, 110.0], index=dates),
        "B": pd.Series([100.0, 110.0], index=dates),
    }
    cm = IndiaCostModel(dp_charge_per_sell=0.0, brokerage_per_order=0.0)
    p = params(max_positions=1, max_per_sector=2)
    closed, _, _ = run_portfolio(raw, closes, {"A": "IT", "B": "IT"}, cm, p)
    assert len(closed) == 1
    assert closed.iloc[0]["ticker"] == "A"  # deterministic alphabetical rank

    p2 = params(max_positions=5, max_per_sector=1)
    closed2, _, _ = run_portfolio(raw, closes, {"A": "IT", "B": "IT"}, cm, p2)
    assert len(closed2) == 1
    assert closed2.iloc[0]["ticker"] == "A"

    # Sector concentration cap: two 20% same-sector positions would total 40% > 30%.
    # max_per_sector=2 allows the second by count, but the 30% value cap skips it.
    p3 = params(capital=10_000.0, max_sector_conc=0.30, max_positions=5, max_per_sector=2)
    closed3, curve3, traded3 = run_portfolio(raw, closes, {"A": "IT", "B": "IT"}, cm, p3)
    assert len(closed3) == 1
    assert closed3.iloc[0]["ticker"] == "A"
    assert traded3 > 0.0
    assert curve3.iloc[-1] > 10_000.0


def test_signals_ignore_future_columns_and_future_rows():
    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "ema_20": [9.0, 9.5, 10.5, 11.0],
        "ema_50": [10.0, 10.0, 10.0, 10.0],
        "close": [9.5, 9.8, 10.8, 11.2],
        "volume_ratio": [0.9, 1.0, 1.2, 1.1],
        "fwd_return_5d": [99.0, -99.0, 0.5, 0.1],
    })
    sig = signal_a_ema_cross(df)
    assert sig.tolist() == [False, False, True, False]

    changed = df.copy()
    changed["fwd_return_5d"] = [-1.0, 2.0, -3.0, 4.0]
    changed.loc[3, ["ema_20", "ema_50", "close", "volume_ratio"]] = [0, 100, 0, 0]
    changed_sig = signal_a_ema_cross(changed)
    assert changed_sig.iloc[:3].tolist() == sig.iloc[:3].tolist()
    # Value at day t computed on only rows <= t matches full-series value at t.
    assert bool(signal_a_ema_cross(df.iloc[:3]).iloc[-1]) == bool(sig.iloc[2])


def test_make_folds_are_non_overlapping_and_cover_all_dates():
    dates = pd.Series(pd.date_range("2021-01-15", "2024-06-15", freq="15D"))
    folds = make_folds(dates)
    assert len(folds) == 7  # 6-month buckets
    for (s1, e1), (s2, e2) in zip(folds, folds[1:]):
        assert e1 == s2
        assert s1 < e1
    assigned = 0
    for d in dates:
        matches = [f for f in folds if f[0] <= d < f[1]]
        assert len(matches) == 1
        assigned += 1
    assert assigned == len(dates)
    assert folds[0][0] == dates.min()
    assert folds[-1][1] > dates.max()


def test_print_fold_table_flags_replay_contamination(tmp_path, capsys):
    trades = pd.DataFrame({
        "entry_date": pd.to_datetime(
            ["2021-02-01", "2021-02-15", "2021-09-01"] * 5
        ),
        "r_net": [0.1, -0.05, 0.2] * 5,
        "net_pnl": [10.0, -5.0, 20.0] * 5,
    })
    folds = [(pd.Timestamp("2021-01-01"), pd.Timestamp("2021-07-01")),
             (pd.Timestamp("2021-07-01"), pd.Timestamp("2022-01-01"))]
    curve = pd.Series(
        [100.0, 101.0, 99.0, 102.0],
        index=pd.to_datetime(["2021-02-01", "2021-03-01", "2021-08-01", "2021-10-01"]),
    )
    print_fold_table(trades, folds, curve, replay_window=None, n_boot=50)
    out_none = capsys.readouterr().out
    assert out_none.count("YES") == 2

    replay = (pd.Timestamp("2021-08-01"), pd.Timestamp("2021-12-31"))
    print_fold_table(trades, folds, curve, replay_window=replay, n_boot=50)
    out_window = capsys.readouterr().out
    # First fold is before the replay window; second overlaps -> exactly one YES.
    assert out_window.count("YES") == 1
    assert out_window.count("no") >= 1
    assert fmt(None) == "n/a"
    assert fmt(float("nan")) == "n/a"
    assert fmt(1.2345, ".2f") == "1.23"


def test_composite_index_regime_and_quality_report():
    dates = pd.date_range("2025-01-01", periods=80, freq="D")
    up = pd.DataFrame({
        "date": dates,
        "close": np.linspace(100, 200, 80),
        "return_1d": np.r_[0.0, np.full(79, 0.01)],
        "atr_14": 1.0,
    })
    flat = pd.DataFrame({
        "date": dates,
        "close": 100.0,
        "return_1d": 0.0,
        "atr_14": 1.0,
    })
    idx = composite_index({"UP": up, "FLAT": flat})
    assert idx.iloc[-1] > idx.iloc[0]
    regime = composite_regime(idx)
    assert (regime.iloc[:60] == "unknown").all()
    assert regime.iloc[-1] == "bull_trend"

    df_dirty = pd.DataFrame({
        "date": dates,
        "return_1d": np.r_[0.0, np.full(79, 0.01)],
    })
    df_dirty.loc[5, "return_1d"] = 0.5
    df_dirty.loc[6, "date"] = dates[5]  # duplicate date
    warnings, extreme = data_quality_report({"TEST": df_dirty})
    assert extreme == 1
    assert any("duplicate dates" in w for w in warnings)
    assert any("unadjusted corporate action" in w for w in warnings)


def test_stats_metrics_and_bootstrap_bounds():
    trades = pd.DataFrame({"r_net": [1.0, -0.5, 2.0, -1.0], "net_pnl": [100.0, -50.0, 200.0, -100.0]})
    m = trade_metrics(trades)
    assert m["n"] == 4
    assert m["win_rate"] == pytest.approx(50.0)
    assert m["exp_r"] == pytest.approx(0.375)
    assert m["exp_inr"] == pytest.approx(37.5)
    assert m["profit_factor"] == pytest.approx(3.0 / 1.5)
    empty = trade_metrics(pd.DataFrame(columns=["r_net", "net_pnl"]))
    assert empty["n"] == 0
    assert np.isnan(empty["win_rate"])

    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    curve = pd.Series([100.0, 110.0, 99.0, 120.0], index=dates)
    em = equity_metrics(curve, 100.0, 500.0)
    assert em["total_return"] == pytest.approx(0.2)
    assert em["max_dd"] == pytest.approx(99.0 / 110.0 - 1.0)
    assert np.isfinite(em["sharpe"])
    assert np.isfinite(em["calmar"])
    assert window_max_drawdown(curve, dates[0], dates[-1]) == pytest.approx(em["max_dd"])
    short = equity_metrics(pd.Series([100.0], index=dates[:1]), 100.0, 0.0)
    assert np.isnan(short["total_return"])

    lo, hi = bootstrap_mean_ci(np.array([-1.0, 0.0, 1.0, 2.0]), 0.05, n_boot=100)
    assert lo <= hi
    lo_b, hi_b = bootstrap_mean_ci(np.array([1.0]), 0.05, n_boot=10)
    assert np.isnan(lo_b) and np.isnan(hi_b)
    clusters = np.array(["m1", "m1", "m2", "m2"])
    lo_c, hi_c = cluster_bootstrap_mean_ci(np.array([1.0, 2.0, -1.0, 0.0]), clusters, 0.05, n_boot=100)
    assert lo_c <= hi_c
    lo_single, hi_single = cluster_bootstrap_mean_ci(
        np.array([1.0, 2.0]), np.array(["m1", "m1"]), 0.05, n_boot=10
    )
    assert np.isnan(lo_single) and np.isnan(hi_single)
