"""
data/corporate_actions.py — Backward adjustment of the bhavcopy warehouse for
splits, bonuses and demergers.

NSE bhavcopy archives are NOT adjusted. Without this, every corporate action leaves a
phantom overnight crash in the price series and corrupts every indicator that
touches it (ATR, EMAs, RSI, returns) for ~50 bars afterwards.

Source of truth: config/corporate_actions.csv
    symbol,ex_date,factor,note
    factor = price_after / price_before at the ex-date:
        1:1 bonus -> 0.5 | 1:10 split -> 0.1 | 1:3 bonus -> 0.75 | demerger -> exchange ratio

Rows dated BEFORE ex_date have prices multiplied by factor and volume divided by it.
Turnover (INR) is left untouched — it is invariant to corporate actions.

Because adjustment is backward, adding an event rewrites a ticker's whole history:
after editing the CSV, rerun the full loader for the affected tickers.
Generate candidate rows with data/detect_corporate_actions.py.
"""
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ACTIONS_PATH = Path("config/corporate_actions.csv")
_PRICE_COLS = ["open", "high", "low", "close"]


def load_actions(path: Path = ACTIONS_PATH) -> pd.DataFrame:
    """Load and validate the corporate-actions CSV. Raises FileNotFoundError if missing."""
    if not path.exists():
        raise FileNotFoundError(path)
    actions = pd.read_csv(path, dtype={"symbol": str})
    missing = {"symbol", "ex_date", "factor"} - set(actions.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    actions["ex_date"] = pd.to_datetime(actions["ex_date"])
    actions["symbol"] = actions["symbol"].str.upper().str.strip()
    if (actions["factor"] <= 0).any():
        raise ValueError(f"{path}: factor must be > 0")
    if actions.duplicated(["symbol", "ex_date"]).any():
        raise ValueError(f"{path}: duplicate (symbol, ex_date) rows")
    if "note" in actions.columns:
        notes = actions["note"].fillna("").astype(str)
    else:
        notes = pd.Series("", index=actions.index, dtype=str)
    actions["is_approx"] = notes.str.contains("approx", case=False, regex=False)
    return actions.sort_values(["symbol", "ex_date"]).reset_index(drop=True)


def adjust_ohlcv(df: pd.DataFrame, symbol: str, actions: pd.DataFrame) -> pd.DataFrame:
    """Return df (date-sorted OHLCV for one symbol) backward-adjusted for its actions."""
    acts = actions[actions["symbol"] == symbol]
    if acts.empty:
        return df
    df = df.copy()
    df["volume"] = df["volume"].astype(float)
    applied = 0
    for a in acts.itertuples(index=False):
        before = df["date"] < a.ex_date
        if not before.any():
            continue
        if getattr(a, "is_approx", False):
            logger.warning(
                "%s: applying APPROX corporate action on %s (factor=%s) - %s",
                symbol,
                a.ex_date.date(),
                a.factor,
                getattr(a, "note", ""),
            )
        df.loc[before, _PRICE_COLS] *= a.factor
        df.loc[before, "volume"] /= a.factor
        applied += 1
    df["volume"] = df["volume"].round().astype("int64")
    if applied:
        logger.info("%s: applied %d corporate action(s)", symbol, applied)
    return df


def pending_actions(actions: pd.DataFrame, symbol: str, after: pd.Timestamp) -> pd.DataFrame:
    """Actions for symbol with ex_date after `after` (not yet reflected in an existing file)."""
    return actions[(actions["symbol"] == symbol) & (actions["ex_date"] > after)]
