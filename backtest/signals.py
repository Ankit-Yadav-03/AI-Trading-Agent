"""
backtest/signals.py — Pure entry-signal functions for the T2.1 mechanical baseline.

Each function takes a per-ticker feature DataFrame (data/features/<TICKER>.parquet,
sorted by date, warm-up rows removed) and returns a boolean Series: True on days
where the entry condition is met at the CLOSE of that day. Entry execution
(next-day open) is handled by the simulator, never here.

Rules:
  - Uses only columns known at the close of day t. The fwd_return_* columns must
    never be referenced.
  - Pure functions: no I/O, no globals mutated. The shadow-mode live baseline
    imports these same functions so backtest and live cannot diverge.

Variants (the declared variant budget is 3; A and B are declared, one slot open):
  A — EMA20/EMA50 cross-up. Fresh, simple, not derived from signal replay.
  B — The system's actual deterministic technical filter (data/signal_replay.py
      apply_long_signal). Its thresholds came from the same warehouse, so any
      result for B is in-sample by construction.
"""
import pandas as pd

from data.signal_replay import apply_long_signal

# Variant A — PROPOSED, chosen a priori, not tuned. volume_ratio replaces the
# delivery-% filter because the feature files contain no delivery column.
VOLUME_RATIO_MIN = 1.0


def signal_a_ema_cross(df: pd.DataFrame) -> pd.Series:
    ema20, ema50 = df["ema_20"], df["ema_50"]
    crossed_up = (ema20.shift(1) <= ema50.shift(1)) & (ema20 > ema50)
    signal = (
        crossed_up
        & (df["close"] > ema50)
        & (df["volume_ratio"] >= VOLUME_RATIO_MIN)
    )
    return signal.fillna(False)


def signal_b_replay(df: pd.DataFrame) -> pd.Series:
    return apply_long_signal(df)


VARIANTS = {
    "A": signal_a_ema_cross,
    "B": signal_b_replay,
}
