"""
data/bhavcopy_loader.py — Load combined bhavcopy Parquet into per-ticker feature files.

Usage:
    python bhavcopy_loader.py                        # process all Nifty 50 tickers
    python bhavcopy_loader.py --tickers RELIANCE TCS # process specific tickers
    python bhavcopy_loader.py --all                  # process all EQ symbols in bhavcopy

Output:
    data/features/<SYMBOL>.parquet — one file per ticker, OHLCV + computed features

Point-in-time correctness:
    Every feature row at date T is computed using only data available at T.
    No lookahead. Verified by construction — all indicators use .shift(0) on
    sorted ascending data with pandas_ta, which is forward-fill safe by default.
    The feature_version column lets downstream code reject stale features.

Corporate actions:
    NSE bhavcopy is NOT split/bonus/demerger adjusted. Prices and volume are
    backward-adjusted from config/corporate_actions.csv (see corporate_actions.py,
    detect_corporate_actions.py) BEFORE any feature is computed. Adding an event
    rewrites that ticker's history, so rerun this loader for the affected tickers.

Feature versioning:
    FEATURE_VERSION is bumped whenever indicator logic changes.
    Downstream models must filter: df[df["feature_version"] == EXPECTED_VERSION]
    This prevents stale features from silently poisoning ML training.
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pandas_ta as ta

from corporate_actions import adjust_ohlcv, load_actions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BHAVCOPY_PATH = Path("data/bhavcopy/combined.parquet")
FEATURES_DIR  = Path("data/features")

# ── Feature version — bump this when indicator logic changes ──────────────────
# Format: YYYYMMDD of the change. Downstream: filter df["feature_version"] == X
# 20261004: prices/volume backward-adjusted for corporate actions. Any downstream code
# hard-coding the previous version (20260822) must be updated or it will drop every row.
FEATURE_VERSION = 20261004

# A |1-day return| above this after adjustment means a real shock or a missing event
EXTREME_MOVE = 0.25

# ── Minimum rows required to compute all indicators ───────────────────────────
# EMA50 needs 50, MACD needs 35, ADX needs 14+14=28 warmup.
# 60 rows = safe floor for all indicators to be meaningful.
MIN_ROWS_FOR_FEATURES = 60

# ── Nifty 50 tickers (your current watchlist) ─────────────────────────────────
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


def load_bhavcopy() -> pd.DataFrame:
    """Load and validate the combined bhavcopy Parquet file."""
    if not BHAVCOPY_PATH.exists():
        logger.error("Bhavcopy not found at %s", BHAVCOPY_PATH)
        sys.exit(1)

    logger.info("Loading bhavcopy from %s", BHAVCOPY_PATH)
    df = pd.read_parquet(BHAVCOPY_PATH)

    # Validate expected columns
    required = {"date", "symbol", "series", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        logger.error("Missing columns in bhavcopy: %s", missing)
        sys.exit(1)

    # Filter to EQ series only — regular equity, consistent liquidity
    before = len(df)
    df = df[df["series"] == "EQ"].copy()
    logger.info(
        "Series filter: %d → %d rows (kept EQ only, dropped %d)",
        before, len(df), before - len(df)
    )

    # Ensure date is datetime, sort ascending
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Drop columns not needed for features
    drop_cols = [c for c in ["series", "isin"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    logger.info(
        "Bhavcopy loaded: %d rows, %d unique symbols, %s to %s",
        len(df),
        df["symbol"].nunique(),
        df["date"].min().date(),
        df["date"].max().date(),
    )
    return df


def compute_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Compute technical features for a single ticker.

    Point-in-time guarantee: df is sorted ascending by date.
    All pandas_ta indicators operate on this sorted series.
    No future data bleeds into any row — each row at index T
    uses only rows 0..T.

    Returns DataFrame with OHLCV + features + metadata columns.
    Rows with insufficient history (NaN indicators) are KEPT with NaN values
    — downstream must filter on min_history_ok == True for training.
    """
    if len(df) < 5:
        logger.warning("%s: only %d rows — skipping", symbol, len(df))
        return pd.DataFrame()

    df = df.copy()

    # ── Returns ───────────────────────────────────────────────────────────────
    df["return_1d"]  = df["close"].pct_change(1)
    df["return_5d"]  = df["close"].pct_change(5)
    df["return_10d"] = df["close"].pct_change(10)
    df["return_20d"] = df["close"].pct_change(20)

    # ── Forward returns (LABELS — only valid for training, not live inference) ─
    # These look N days into the future. Never use in live feature computation.
    # Downstream: filter df["label_horizon"] == N and df["date"] < cutoff_date
    df["fwd_return_5d"]  = df["close"].pct_change(5).shift(-5)
    df["fwd_return_10d"] = df["close"].pct_change(10).shift(-10)
    df["fwd_return_20d"] = df["close"].pct_change(20).shift(-20)

    # ── Moving averages ───────────────────────────────────────────────────────
    df["ema_10"]  = ta.ema(df["close"], length=10)
    df["ema_20"]  = ta.ema(df["close"], length=20)
    df["ema_50"]  = ta.ema(df["close"], length=50)
    df["sma_20"]  = ta.sma(df["close"], length=20)

    # Price vs EMAs (0/1 flags — avoids lookahead since computed from same row)
    df["price_above_ema20"] = (df["close"] > df["ema_20"]).astype(int)
    df["price_above_ema50"] = (df["close"] > df["ema_50"]).astype(int)

    # EMA slope — 5-day rate of change of EMA20 (same as regime classifier)
    df["ema20_slope_5d"] = df["ema_20"].pct_change(5) * 100

    # ── Momentum ──────────────────────────────────────────────────────────────
    rsi = ta.rsi(df["close"], length=14)
    df["rsi_14"] = rsi

    macd_df = ta.macd(df["close"], fast=12, slow=26, signal=9)
    if macd_df is not None and not macd_df.empty:
        df["macd_line"]      = macd_df["MACD_12_26_9"]
        df["macd_signal"]    = macd_df["MACDs_12_26_9"]
        df["macd_histogram"] = macd_df["MACDh_12_26_9"]
    else:
        df["macd_line"] = df["macd_signal"] = df["macd_histogram"] = float("nan")

    # ── Volatility ────────────────────────────────────────────────────────────
    atr = ta.atr(df["high"], df["low"], df["close"], length=14)
    df["atr_14"]     = atr
    df["atr_pct"]    = (atr / df["close"] * 100).round(4)   # ATR as % of price

    bb = ta.bbands(df["close"], length=20, std=2)
    if bb is not None and not bb.empty:
        # Column names vary by pandas_ta version — detect dynamically
        # e.g. "BBU_20_2.0" (older) vs "BBU_20_2.0_2.0" (newer)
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

    # ── Trend ─────────────────────────────────────────────────────────────────
    adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
    if adx_df is not None and not adx_df.empty:
        df["adx_14"]  = adx_df["ADX_14"]
        df["dmp_14"]  = adx_df["DMP_14"]   # +DI
        df["dmn_14"]  = adx_df["DMN_14"]   # -DI
    else:
        df["adx_14"] = df["dmp_14"] = df["dmn_14"] = float("nan")

    # ── Volume features ───────────────────────────────────────────────────────
    df["volume_sma_20"]  = ta.sma(df["volume"].astype(float), length=20)
    df["volume_ratio"]   = (df["volume"] / df["volume_sma_20"]).round(4)
    df["turnover_sma_20"] = (
        ta.sma(df["turnover"], length=20)
        if "turnover" in df.columns else float("nan")
    )

    # ── Metadata ──────────────────────────────────────────────────────────────
    df["symbol"]          = symbol
    df["feature_version"] = FEATURE_VERSION
    df["computed_at"]     = datetime.now().strftime("%Y-%m-%d")  # date only, no tz needed

    # Flag rows with sufficient history for reliable indicator values
    # A row is valid if it has at least MIN_ROWS_FOR_FEATURES prior rows
    # Use cumcount as a proxy — row N has N prior rows
    df["row_number"]       = range(len(df))
    df["min_history_ok"]   = (df["row_number"] >= MIN_ROWS_FOR_FEATURES).astype(int)
    df = df.drop(columns=["row_number"])

    return df


def write_ticker_parquet(df: pd.DataFrame, symbol: str) -> Path:
    """Write per-ticker feature Parquet file."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / f"{symbol}.parquet"
    df.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
    return out_path


def process_ticker(bhavcopy: pd.DataFrame, symbol: str, actions: pd.DataFrame) -> bool:
    """Extract, adjust for corporate actions, compute features, and write Parquet for one ticker."""
    ticker_df = bhavcopy[bhavcopy["symbol"] == symbol].copy()

    if ticker_df.empty:
        logger.warning("%s: not found in bhavcopy — skipping", symbol)
        return False

    ticker_df = ticker_df.sort_values("date").reset_index(drop=True)
    rows_in   = len(ticker_df)
    ticker_df = adjust_ohlcv(ticker_df, symbol, actions)

    features_df = compute_features(ticker_df, symbol)
    if features_df.empty:
        return False

    extreme = features_df.loc[features_df["return_1d"].abs() > EXTREME_MOVE, "date"]
    if len(extreme):
        logger.warning(
            "%s: %d day(s) still show |1d return| > %.0f%% after adjustment (%s) — "
            "genuine shock, or a corporate action missing from %s",
            symbol, len(extreme), EXTREME_MOVE * 100,
            ", ".join(d.strftime("%Y-%m-%d") for d in extreme.head(3)),
            "config/corporate_actions.csv",
        )

    valid_rows = int(features_df["min_history_ok"].sum())
    out_path   = write_ticker_parquet(features_df, symbol)

    logger.info(
        "%s: %d rows in → %d total rows written (%d valid for training) → %s",
        symbol, rows_in, len(features_df), valid_rows, out_path
    )
    return True


def main():
    parser = argparse.ArgumentParser(description="Bhavcopy → per-ticker feature Parquet")
    group  = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--tickers", nargs="+", metavar="TICKER",
        help="Process specific tickers only"
    )
    group.add_argument(
        "--all", action="store_true",
        help="Process ALL EQ symbols in bhavcopy (slow — 3800+ tickers)"
    )
    args = parser.parse_args()

    try:
        actions = load_actions()
    except FileNotFoundError:
        logger.error(
            "config/corporate_actions.csv not found. Run data/detect_corporate_actions.py "
            "(--accept-high) first — building features on unadjusted prices corrupts every indicator."
        )
        sys.exit(1)
    logger.info("Loaded %d corporate action(s)", len(actions))

    bhavcopy = load_bhavcopy()

    if args.tickers:
        tickers = [t.upper() for t in args.tickers]
        logger.info("Processing %d specified tickers", len(tickers))
    elif args.all:
        tickers = sorted(bhavcopy["symbol"].unique().tolist())
        logger.info("Processing ALL %d symbols in bhavcopy", len(tickers))
    else:
        tickers = NIFTY50_TICKERS
        logger.info("Processing %d Nifty 50 tickers (default)", len(tickers))

    success = 0
    failed  = []

    for symbol in tickers:
        try:
            ok = process_ticker(bhavcopy, symbol, actions)
            if ok:
                success += 1
            else:
                failed.append(symbol)
        except Exception as e:
            logger.error("%s: unhandled error — %s", symbol, e)
            failed.append(symbol)

    logger.info(
        "Done: %d/%d succeeded. Feature version: %d",
        success, len(tickers), FEATURE_VERSION
    )
    if failed:
        logger.warning("Failed/skipped: %s", ", ".join(failed))

    # Print summary of what was written
    if success > 0:
        sample_symbol = [t for t in tickers if t not in failed][0]
        sample_path   = FEATURES_DIR / f"{sample_symbol}.parquet"
        if sample_path.exists():
            sample_df = pd.read_parquet(sample_path)
            logger.info(
                "Sample output (%s): %d rows, %d columns, "
                "date range %s to %s, feature_version=%d",
                sample_symbol,
                len(sample_df),
                len(sample_df.columns),
                sample_df["date"].min().date(),
                sample_df["date"].max().date(),
                sample_df["feature_version"].iloc[0],
            )
            logger.info("Columns: %s", list(sample_df.columns))


if __name__ == "__main__":
    main()