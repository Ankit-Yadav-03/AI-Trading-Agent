"""
data/bhavcopy_append.py — Append new daily bhavcopy data to existing per-ticker Parquet files.

Run this after downloading the latest bhavcopy and merging it into combined.parquet.
Only processes new rows — never reprocesses existing history.

Usage:
    python data/bhavcopy_append.py                        # update all Nifty 50 tickers
    python data/bhavcopy_append.py --tickers RELIANCE TCS # update specific tickers
    python data/bhavcopy_append.py --since 2026-08-01     # force update from date

Point-in-time correctness:
    Indicators are recomputed on a rolling window of (WARMUP_ROWS + new_rows).
    Only rows with date > last_existing_date are appended.
    No existing rows are modified.

Corporate actions:
    Existing files are already adjusted. If config/corporate_actions.csv holds an event
    dated after a file's last row, appending would leave pre-event rows unadjusted, so
    that ticker is refused until the full loader is rerun. New rows that jump > 25%
    overnight are appended but logged — run data/detect_corporate_actions.py.

Feature version:
    Must match FEATURE_VERSION in bhavcopy_loader.py.
    If you bump the version there, re-run the full loader instead of this script.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import pandas_ta as ta

from corporate_actions import load_actions, pending_actions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BHAVCOPY_PATH   = Path("data/bhavcopy/combined.parquet")
FEATURES_DIR    = Path("data/features")
FEATURE_VERSION = 20261004   # must match bhavcopy_loader.py

# How many existing rows to load as indicator warmup context.
# Must be >= max indicator period (EMA50=50, ADX=28, MACD=35) + buffer.
WARMUP_ROWS = 100

NIFTY50_TICKERS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL", "KOTAKBANK",
    "LT", "AXISBANK", "BAJFINANCE", "ASIANPAINT", "MARUTI",
    "HCLTECH", "SUNPHARMA", "TITAN", "WIPRO", "ULTRACEMCO",
    "NESTLEIND", "ADANIPORTS", "POWERGRID", "NTPC", "TECHM",
    "BAJAJ-AUTO", "ONGC", "COALINDIA", "JSWSTEEL", "TATASTEEL",
    "GRASIM", "DRREDDY", "DIVISLAB", "CIPLA", "EICHERMOT",
    "HEROMOTOCO", "HINDALCO", "INDUSINDBK", "M&M", "BAJAJFINSV",
    "APOLLOHOSP", "TATACONSUM", "ADANIGREEN", "BPCL", "BRITANNIA",
    "SIEMENS", "HDFCLIFE", "SBILIFE", "VEDL", "DLF",
]


def load_bhavcopy_eq() -> pd.DataFrame:
    """Load combined bhavcopy, EQ series only, sorted ascending."""
    if not BHAVCOPY_PATH.exists():
        logger.error("Bhavcopy not found at %s", BHAVCOPY_PATH)
        sys.exit(1)

    df = pd.read_parquet(BHAVCOPY_PATH)
    df = df[df["series"] == "EQ"].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    drop_cols = [c for c in ["series", "isin"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    return df


def _compute_features_on_window(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Compute all features on df (which includes warmup rows + new rows).
    Identical logic to bhavcopy_loader.py — keep these in sync.
    If you change indicators here, change them in the loader too and bump FEATURE_VERSION.
    """
    from datetime import datetime

    MIN_ROWS = 60
    df = df.copy()

    df["return_1d"]  = df["close"].pct_change(1)
    df["return_5d"]  = df["close"].pct_change(5)
    df["return_10d"] = df["close"].pct_change(10)
    df["return_20d"] = df["close"].pct_change(20)
    df["fwd_return_5d"]  = df["close"].pct_change(5).shift(-5)
    df["fwd_return_10d"] = df["close"].pct_change(10).shift(-10)
    df["fwd_return_20d"] = df["close"].pct_change(20).shift(-20)

    df["ema_10"] = ta.ema(df["close"], length=10)
    df["ema_20"] = ta.ema(df["close"], length=20)
    df["ema_50"] = ta.ema(df["close"], length=50)
    df["sma_20"] = ta.sma(df["close"], length=20)
    df["price_above_ema20"] = (df["close"] > df["ema_20"]).astype(int)
    df["price_above_ema50"] = (df["close"] > df["ema_50"]).astype(int)
    df["ema20_slope_5d"] = df["ema_20"].pct_change(5) * 100

    df["rsi_14"] = ta.rsi(df["close"], length=14)

    macd_df = ta.macd(df["close"], fast=12, slow=26, signal=9)
    if macd_df is not None and not macd_df.empty:
        df["macd_line"]      = macd_df["MACD_12_26_9"]
        df["macd_signal"]    = macd_df["MACDs_12_26_9"]
        df["macd_histogram"] = macd_df["MACDh_12_26_9"]
    else:
        df["macd_line"] = df["macd_signal"] = df["macd_histogram"] = float("nan")

    atr = ta.atr(df["high"], df["low"], df["close"], length=14)
    df["atr_14"]  = atr
    df["atr_pct"] = (atr / df["close"] * 100).round(4)

    bb = ta.bbands(df["close"], length=20, std=2)
    if bb is not None and not bb.empty:
        _bb_upper = next((c for c in bb.columns if c.startswith("BBU_")), None)
        _bb_mid   = next((c for c in bb.columns if c.startswith("BBM_")), None)
        _bb_lower = next((c for c in bb.columns if c.startswith("BBL_")), None)
        _bb_pct_b = next((c for c in bb.columns if c.startswith("BBP_")), None)
        if all([_bb_upper, _bb_mid, _bb_lower, _bb_pct_b]):
            df["bb_upper"] = bb[_bb_upper]
            df["bb_mid"]   = bb[_bb_mid]
            df["bb_lower"] = bb[_bb_lower]
            df["bb_pct_b"] = bb[_bb_pct_b]
            df["bb_width"] = (
                (bb[_bb_upper] - bb[_bb_lower]) / bb[_bb_mid] * 100
            ).round(4)
        else:
            for col in ["bb_upper", "bb_mid", "bb_lower", "bb_width", "bb_pct_b"]:
                df[col] = float("nan")
    else:
        for col in ["bb_upper", "bb_mid", "bb_lower", "bb_width", "bb_pct_b"]:
            df[col] = float("nan")

    adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
    if adx_df is not None and not adx_df.empty:
        df["adx_14"] = adx_df["ADX_14"]
        df["dmp_14"] = adx_df["DMP_14"]
        df["dmn_14"] = adx_df["DMN_14"]
    else:
        df["adx_14"] = df["dmp_14"] = df["dmn_14"] = float("nan")

    df["volume_sma_20"]   = ta.sma(df["volume"].astype(float), length=20)
    df["volume_ratio"]    = (df["volume"] / df["volume_sma_20"]).round(4)
    df["turnover_sma_20"] = (
        ta.sma(df["turnover"], length=20)
        if "turnover" in df.columns else float("nan")
    )

    df["symbol"]          = symbol
    df["feature_version"] = FEATURE_VERSION
    df["computed_at"]     = datetime.now().strftime("%Y-%m-%d")
    df["row_number"]      = range(len(df))
    df["min_history_ok"]  = (df["row_number"] >= MIN_ROWS).astype(int)
    df = df.drop(columns=["row_number"])

    return df


def append_ticker(
    bhavcopy: pd.DataFrame,
    symbol: str,
    actions: pd.DataFrame,
    since: pd.Timestamp | None = None,
) -> str:
    """
    Append new rows to an existing ticker Parquet file.

    Returns one of:
      "appended N rows"
      "up to date"
      "no existing file — run full loader"
      "corporate action pending — run full loader"
      "not in bhavcopy"
      "error: <msg>"
    """
    out_path = FEATURES_DIR / f"{symbol}.parquet"

    if not out_path.exists():
        return "no existing file — run full loader first"

    # Get new bhavcopy rows for this ticker
    new_raw = bhavcopy[bhavcopy["symbol"] == symbol].copy()
    if new_raw.empty:
        return "not in bhavcopy"

    new_raw = new_raw.sort_values("date").reset_index(drop=True)

    # Find cutoff date — last date in existing file (or --since override)
    existing = pd.read_parquet(out_path, columns=["date"])
    last_existing_date = pd.to_datetime(existing["date"]).max()

    if not pending_actions(actions, symbol, last_existing_date).empty:
        return "corporate action pending — run full loader"

    cutoff = since if since is not None else last_existing_date
    new_rows = new_raw[new_raw["date"] > cutoff]

    if new_rows.empty:
        return "up to date"

    # Load last WARMUP_ROWS from existing file as indicator warmup context
    existing_full = pd.read_parquet(out_path)
    existing_full["date"] = pd.to_datetime(existing_full["date"])

    # Only keep OHLCV columns from warmup — feature columns will be recomputed
    ohlcv_cols = ["date", "open", "high", "low", "close", "volume", "turnover"]
    warmup_ohlcv = [c for c in ohlcv_cols if c in existing_full.columns]
    warmup = existing_full.tail(WARMUP_ROWS)[warmup_ohlcv].copy()

    # Combine warmup + new rows → recompute features on full window
    combined = pd.concat([warmup, new_rows[warmup_ohlcv]], ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)

    featured = _compute_features_on_window(combined, symbol)

    # Keep only genuinely new rows (after cutoff)
    new_featured = featured[featured["date"] > cutoff].copy()

    if new_featured.empty:
        return "up to date"

    shocks = new_featured.loc[new_featured["return_1d"].abs() > 0.25, "date"]
    if len(shocks):
        logger.warning(
            "%s: new row(s) with |1d return| > 25%% (%s) — genuine shock, or an unrecorded "
            "corporate action: run data/detect_corporate_actions.py",
            symbol, ", ".join(d.strftime("%Y-%m-%d") for d in shocks.head(3))
        )

    # Ensure column order matches existing file before appending
    expected_cols = list(existing_full.columns)
    new_featured   = new_featured.reindex(columns=expected_cols)

    # Append to existing file
    appended = pd.concat([existing_full, new_featured], ignore_index=True)
    appended = appended.drop_duplicates(subset=["date"], keep="last")
    appended = appended.sort_values("date").reset_index(drop=True)
    appended.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")

    return f"appended {len(new_featured)} rows (now {len(appended)} total)"


def main():
    parser = argparse.ArgumentParser(
        description="Append new bhavcopy data to per-ticker feature Parquet files"
    )
    parser.add_argument(
        "--tickers", nargs="+", metavar="TICKER",
        help="Update specific tickers only"
    )
    parser.add_argument(
        "--since", metavar="YYYY-MM-DD",
        help="Force update from this date (reprocesses rows after this date)"
    )
    args = parser.parse_args()

    since = pd.Timestamp(args.since) if args.since else None
    tickers = [t.upper() for t in args.tickers] if args.tickers else NIFTY50_TICKERS

    logger.info(
        "Loading bhavcopy for append (%d tickers%s)",
        len(tickers),
        f", since={args.since}" if since else ""
    )
    try:
        actions = load_actions()
    except FileNotFoundError:
        logger.error("config/corporate_actions.csv not found — run "
                     "data/detect_corporate_actions.py (--accept-high) first")
        sys.exit(1)
    bhavcopy = load_bhavcopy_eq()

    results = {"appended": [], "up_to_date": [], "missing": [], "error": []}

    for symbol in tickers:
        try:
            status = append_ticker(bhavcopy, symbol, actions, since=since)
            if status.startswith("appended"):
                logger.info("%s: %s", symbol, status)
                results["appended"].append(symbol)
            elif status == "up to date":
                logger.debug("%s: already up to date", symbol)
                results["up_to_date"].append(symbol)
            elif "run full loader" in status:
                logger.warning("%s: %s", symbol, status)
                results["missing"].append(symbol)
            else:
                logger.warning("%s: %s", symbol, status)
                results["error"].append(symbol)
        except Exception as e:
            logger.error("%s: unhandled error — %s", symbol, e)
            results["error"].append(symbol)

    logger.info(
        "Append complete: %d updated, %d already current, %d missing, %d errors",
        len(results["appended"]),
        len(results["up_to_date"]),
        len(results["missing"]),
        len(results["error"]),
    )
    if results["missing"]:
        logger.warning(
            "Run full loader for missing tickers: python data/bhavcopy_loader.py "
            "--tickers %s", " ".join(results["missing"])
        )
    if results["error"]:
        logger.error("Errors on: %s", ", ".join(results["error"]))


if __name__ == "__main__":
    main()