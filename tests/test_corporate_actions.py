"""Corporate-action loading and backward OHLCV adjustment tests."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.corporate_actions import (
    ACTIONS_PATH,
    adjust_ohlcv,
    load_actions,
    pending_actions,
)

CSV_PATH = Path(__file__).resolve().parents[1] / "config" / "corporate_actions.csv"


def _series(dates, *, price=100.0, volume=1000):
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "open": price,
        "high": price * 1.01,
        "low": price * 0.99,
        "close": price,
        "volume": volume,
        "turnover": price * volume,
    })


def test_corporate_actions_csv_has_all_15_rows_and_loads():
    actions = load_actions(CSV_PATH)
    assert len(actions) == 15
    assert list(actions.columns[:4]) == ["symbol", "ex_date", "factor", "note"]
    assert actions["symbol"].is_unique or not actions.duplicated(["symbol", "ex_date"]).any()
    assert actions["symbol"].str.match(r"^[A-Z0-9&-]+$").all()
    assert actions["factor"].gt(0).all()
    # The default path resolves relative to the working directory/repo root.
    assert (Path.cwd() / ACTIONS_PATH).resolve() == CSV_PATH.resolve()


def test_all_15_csv_rows_parse_and_apply():
    actions = load_actions(CSV_PATH)
    applied_count = 0
    for row in actions.itertuples(index=False):
        ex = row.ex_date
        dates = [ex - pd.Timedelta(days=2), ex - pd.Timedelta(days=1), ex, ex + pd.Timedelta(days=1)]
        df = _series(dates, price=100.0, volume=1000)
        single = actions[(actions["symbol"] == row.symbol) & (actions["ex_date"] == ex)]
        out = adjust_ohlcv(df, row.symbol, single)
        before = out["date"] < ex
        after = ~before
        assert np.allclose(out.loc[before, "close"], 100.0 * row.factor)
        assert np.allclose(out.loc[before, "open"], 100.0 * row.factor)
        assert np.allclose(out.loc[before, "high"], 101.0 * row.factor)
        assert np.allclose(out.loc[before, "low"], 99.0 * row.factor)
        assert (out.loc[before, "volume"] == round(1000 / row.factor)).all()
        assert np.allclose(out.loc[after, "close"], 100.0)
        assert (out.loc[after, "volume"] == 1000).all()
        applied_count += 1
    assert applied_count == 15


def test_no_price_jump_across_ex_date_for_split():
    actions = pd.DataFrame({
        "symbol": ["TEST"],
        "ex_date": [pd.Timestamp("2025-01-10")],
        "factor": [0.1],
        "note": ["1:10 split"],
    })
    dates = pd.bdate_range("2025-01-06", "2025-01-14")
    # Before split stock trades at 1000; on/after ex-date at 100 (10x shares).
    closes = [1000.0 if d < pd.Timestamp("2025-01-10") else 100.0 for d in dates]
    df = pd.DataFrame({
        "date": dates,
        "open": closes,
        "high": [c * 1.02 for c in closes],
        "low": [c * 0.98 for c in closes],
        "close": closes,
        "volume": [5000 if d < pd.Timestamp("2025-01-10") else 50000 for d in dates],
        "turnover": [c * v for c, v in zip(closes, [5000 if d < pd.Timestamp("2025-01-10") else 50000 for d in dates])],
    })
    out = adjust_ohlcv(df, "TEST", actions)
    out = out.sort_values("date").reset_index(drop=True)

    ex_idx = out.index[out["date"] == pd.Timestamp("2025-01-10")][0]
    assert out.loc[ex_idx - 1, "close"] == pytest.approx(100.0)
    assert out.loc[ex_idx, "close"] == pytest.approx(100.0)
    jump = abs(out.loc[ex_idx, "close"] / out.loc[ex_idx - 1, "close"] - 1.0)
    assert jump == pytest.approx(0.0, abs=1e-12)

    # Volume is adjusted in the inverse direction and becomes continuous too.
    assert out.loc[ex_idx - 1, "volume"] == 50000
    assert out.loc[ex_idx, "volume"] == 50000
    # Turnover is invariant.
    assert out.loc[ex_idx - 1, "turnover"] == pytest.approx(1000.0 * 5000.0)
    assert out.loc[ex_idx, "turnover"] == pytest.approx(100.0 * 50000.0)


def test_multiple_actions_compound_backward():
    actions = load_actions(CSV_PATH)
    nestle = actions[actions["symbol"] == "NESTLEIND"].sort_values("ex_date")
    assert len(nestle) == 2
    dates = pd.to_datetime(["2023-12-01", "2024-01-05", "2025-08-07", "2025-08-08", "2025-09-01"])
    df = _series(dates, price=1000.0, volume=1000)
    out = adjust_ohlcv(df, "NESTLEIND", actions).set_index("date")

    # Before 2024-01-05 split (0.1): also adjusted by later 2025 bonus (0.5).
    assert out.loc[pd.Timestamp("2023-12-01"), "close"] == pytest.approx(1000.0 * 0.1 * 0.5)
    # Between the two events: only 2025 bonus applied.
    assert out.loc[pd.Timestamp("2024-01-05"), "close"] == pytest.approx(1000.0 * 0.5)
    assert out.loc[pd.Timestamp("2025-08-07"), "close"] == pytest.approx(1000.0 * 0.5)
    # On/after second ex-date: unchanged.
    assert out.loc[pd.Timestamp("2025-08-08"), "close"] == pytest.approx(1000.0)
    assert out.loc[pd.Timestamp("2025-09-01"), "close"] == pytest.approx(1000.0)

    assert out.loc[pd.Timestamp("2023-12-01"), "volume"] == 20000
    assert out.loc[pd.Timestamp("2024-01-05"), "volume"] == 2000
    assert out.loc[pd.Timestamp("2025-08-08"), "volume"] == 1000


def test_approx_rows_are_flagged_and_warn_when_applied(caplog):
    actions = load_actions(CSV_PATH)
    assert "is_approx" in actions.columns
    assert actions["is_approx"].dtype == bool
    approx_symbols = set(actions.loc[actions["is_approx"], "symbol"])
    assert approx_symbols == {"SIEMENS", "VEDL"}
    assert actions.loc[actions["is_approx"], "is_approx"].sum() == 2
    # All other rows are exact/confirmed flags.
    assert int((~actions["is_approx"]).sum()) == 13

    row = actions[actions["symbol"] == "SIEMENS"].iloc[0]
    df = _series([row["ex_date"] - pd.Timedelta(days=1), row["ex_date"]], price=100.0, volume=1000)
    with caplog.at_level(logging.WARNING, logger="data.corporate_actions"):
        adjust_ohlcv(df, "SIEMENS", actions)
    assert any("APPROX" in rec.message or "approx" in rec.message.lower() for rec in caplog.records)


def test_adjust_no_actions_and_other_columns_preserved():
    actions = load_actions(CSV_PATH)
    df = _series(["2025-01-01", "2025-01-02"], price=100.0, volume=1234.0)
    result = adjust_ohlcv(df, "NOT_IN_CSV", actions)
    assert result.equals(df)

    one = actions[actions["symbol"] == "WIPRO"].copy()
    out = adjust_ohlcv(df, "WIPRO", one)
    assert out["volume"].dtype == "int64"
    assert list(out["date"]) == list(df["date"])
    assert out["turnover"].tolist() == df["turnover"].tolist()
    # Input is not mutated (backward adjustment returns a copy).
    assert df["close"].tolist() == [100.0, 100.0]


def test_adjust_skips_action_when_no_rows_before_ex_date():
    actions = load_actions(CSV_PATH)
    row = actions[actions["symbol"] == "WIPRO"].iloc[0]
    df = _series([row["ex_date"], row["ex_date"] + pd.Timedelta(days=1)], price=100.0, volume=1000)
    out = adjust_ohlcv(df, "WIPRO", actions)
    assert out["close"].tolist() == [100.0, 100.0]
    assert out["volume"].tolist() == [1000, 1000]


def test_pending_actions_filters_after_date():
    actions = load_actions(CSV_PATH)
    pending = pending_actions(actions, "NESTLEIND", pd.Timestamp("2024-06-01"))
    assert pending["ex_date"].tolist() == [pd.Timestamp("2025-08-08")]
    assert pending_actions(actions, "NESTLEIND", pd.Timestamp("2030-01-01")).empty


def test_load_actions_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_actions(tmp_path / "missing.csv")

    missing_cols = tmp_path / "missing.csv"
    missing_cols.write_text("symbol,ex_date\nABC,2025-01-01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_actions(missing_cols)

    negative = tmp_path / "negative.csv"
    negative.write_text("symbol,ex_date,factor,note\nabc,2025-01-01,0,test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="factor must be > 0"):
        load_actions(negative)

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        "symbol,ex_date,factor,note\nabc,2025-01-01,0.5,a\nABC,2025-01-01,0.5,b\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_actions(duplicate)

    normal = tmp_path / "normal.csv"
    normal.write_text(
        "symbol,ex_date,factor,note\n b ,2025-02-01,0.5,ok\nA,2025-01-01,0.75,ok\n",
        encoding="utf-8",
    )
    loaded = load_actions(normal)
    assert loaded["symbol"].tolist() == ["A", "B"]
    assert loaded["is_approx"].tolist() == [False, False]
