"""
data/export_ml_dataset.py — Export ML training dataset from live trade history.

Produces a dataset where:
  X = technical features at entry date (from Parquet feature files)
  y = hit_target (market outcome — did price reach target before stop?)

This dataset is FULLY LLM-INDEPENDENT:
  - Features come from price/volume data, not LLM outputs
  - Labels come from actual price movement, not LLM decisions
  - Switching from qwen3:8b to any other LLM does not invalidate this data

LLM audit columns (llm_conviction, llm_signal_agreement, llm_direction) are
included as METADATA only — never use them as training features. They exist
so you can analyze whether LLM quality correlates with outcomes post-hoc.

Usage:
    python data/export_ml_dataset.py                    # export all closed trades
    python data/export_ml_dataset.py --min-trades 50    # only export if enough data
    python data/export_ml_dataset.py --output ml_data/  # custom output directory

Output:
    data/ml_dataset.parquet  — full dataset with all columns
    data/ml_dataset_X.parquet — features only (ready for model training)
    data/ml_dataset_y.parquet — labels only
    data/ml_dataset_report.txt — dataset summary and class balance

Run this periodically (e.g. monthly) as trade history accumulates.
Minimum useful dataset size: 200 labeled trades.
Recommended before training: 500+ labeled trades.
"""

import argparse
import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

FEATURES_DIR = Path("data/features")
OUTPUT_DIR   = Path("data")

# ── Feature columns used for ML training ──────────────────────────────────────
# These are price/volume derived — no LLM involvement.
# Do NOT add llm_* columns here — they are metadata only.
ML_FEATURE_COLS = [
    # Momentum
    "rsi_14",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    # Trend
    "adx_14",
    "dmp_14",
    "dmn_14",
    "ema20_slope_5d",
    "price_above_ema20",
    "price_above_ema50",
    # Volatility
    "atr_pct",          # ATR as % of price — normalized across tickers
    "bb_width",
    "bb_pct_b",
    # Volume
    "volume_ratio",
    # Recent price action
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    # Derived from trade context (not from Parquet — computed at export time)
    "holding_days",     # how long the trade was held
    "stop_pct",         # stop distance as % of entry (risk taken)
    "target_pct",       # target distance as % of entry (reward potential)
    "rr_ratio",         # reward/risk ratio at entry
]

# ── Metadata columns (audit only — never training features) ───────────────────
METADATA_COLS = [
    "trade_id",
    "ticker",
    "direction",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "net_pnl",
    "net_pnl_pct",
    "close_reason",
    "entry_source",       # "analysis" or "scale_reentry"
    # LLM audit — stored but never used as features
    "llm_conviction",
    "llm_signal_agreement",
    "llm_direction",
    "llm_thesis_id",
]


async def fetch_closed_trades(db_path: str) -> pd.DataFrame:
    """
    Fetch all closed trades with labeled outcomes from SQLite.
    Returns only trades where hit_target is not None.
    """
    try:
        import aiosqlite
    except ImportError:
        # Fallback to synchronous sqlite3
        import sqlite3
        conn = sqlite3.connect(db_path)
        query = """
            SELECT
                t.id            AS trade_id,
                t.ticker,
                t.direction,
                t.entry_price,
                t.exit_price,
                t.shares,
                t.net_pnl,
                t.net_pnl_pct,
                t.holding_days,
                t.close_reason,
                t.entry_source,
                t.hit_target,
                t.opened_at     AS entry_date,
                t.closed_at     AS exit_date,
                th.conviction   AS llm_conviction,
                th.signal_agreement AS llm_signal_agreement,
                th.direction    AS llm_direction,
                th.id           AS llm_thesis_id,
                th.stop_loss,
                th.take_profit
            FROM trades t
            LEFT JOIN trade_theses th ON th.id = t.thesis_id
            WHERE t.status IN ('closed', 'stopped_out')
              AND t.hit_target IS NOT NULL
            ORDER BY t.opened_at ASC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("""
            SELECT
                t.id            AS trade_id,
                t.ticker,
                t.direction,
                t.entry_price,
                t.exit_price,
                t.shares,
                t.net_pnl,
                t.net_pnl_pct,
                t.holding_days,
                t.close_reason,
                t.entry_source,
                t.hit_target,
                t.opened_at     AS entry_date,
                t.closed_at     AS exit_date,
                th.conviction   AS llm_conviction,
                th.signal_agreement AS llm_signal_agreement,
                th.direction    AS llm_direction,
                th.id           AS llm_thesis_id,
                th.stop_loss,
                th.take_profit
            FROM trades t
            LEFT JOIN trade_theses th ON th.id = t.thesis_id
            WHERE t.status IN ('closed', 'stopped_out')
              AND t.hit_target IS NOT NULL
            ORDER BY t.opened_at ASC
        """) as cursor:
            rows = await cursor.fetchall()
            return pd.DataFrame([dict(r) for r in rows])


def load_features_at_date(ticker: str, entry_date: pd.Timestamp) -> dict:
    """
    Load the feature row for a ticker on its entry date.
    Returns dict of feature values, or empty dict if not found.

    Point-in-time safe: we use the feature row FOR the entry date,
    which was computed using only data up to and including that date.
    """
    path = FEATURES_DIR / f"{ticker}.parquet"
    if not path.exists():
        return {}

    df = pd.read_parquet(path, columns=["date"] + [
        c for c in ML_FEATURE_COLS
        if c not in ("holding_days", "stop_pct", "target_pct", "rr_ratio")
    ])
    df["date"] = pd.to_datetime(df["date"])

    # Find exact date match first
    match = df[df["date"] == entry_date]
    if match.empty:
        # Look for closest prior date (handles weekends/holidays)
        prior = df[df["date"] <= entry_date]
        if prior.empty:
            return {}
        match = prior.tail(1)

    row = match.iloc[0].to_dict()
    row.pop("date", None)
    return row


def compute_trade_derived_features(trade_row: pd.Series) -> dict:
    """
    Compute features derived from trade parameters — not from Parquet.
    These capture the risk/reward setup at entry, independent of LLM.
    """
    entry  = trade_row.get("entry_price", 0)
    stop   = trade_row.get("stop_loss", 0)
    target = trade_row.get("take_profit", 0)

    stop_pct   = abs(entry - stop)   / entry * 100 if entry > 0 else None
    target_pct = abs(target - entry) / entry * 100 if entry > 0 else None
    rr_ratio   = (target_pct / stop_pct) if (stop_pct and stop_pct > 0) else None

    return {
        "holding_days": trade_row.get("holding_days"),
        "stop_pct":     round(stop_pct, 4)   if stop_pct   else None,
        "target_pct":   round(target_pct, 4) if target_pct else None,
        "rr_ratio":     round(rr_ratio, 4)   if rr_ratio   else None,
    }


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical columns for ML.
    Direction: long=1, short=0
    All other categoricals stay as-is in metadata — not in feature set.
    """
    if "direction" in df.columns:
        df["direction_encoded"] = (df["direction"] == "long").astype(int)
    return df


async def build_dataset(db_path: str, min_trades: int) -> pd.DataFrame | None:
    """
    Main dataset builder. Returns combined DataFrame or None if insufficient data.
    """
    logger.info("Fetching closed trades from %s", db_path)
    trades_df = await fetch_closed_trades(db_path)

    if trades_df.empty:
        logger.warning("No labeled closed trades found. "
                       "hit_target column may not be populated yet.")
        return None

    n_total = len(trades_df)
    logger.info("Found %d labeled closed trades", n_total)

    if n_total < min_trades:
        logger.warning(
            "Only %d trades found — minimum is %d for meaningful ML training. "
            "Continue accumulating live trade data.",
            n_total, min_trades
        )
        return None

    # Class balance check
    positive = (trades_df["hit_target"] == 1).sum()
    negative = (trades_df["hit_target"] == 0).sum()
    logger.info(
        "Class balance: hit_target=1 (profitable): %d (%.1f%%) | "
        "hit_target=0 (stopped/reversed): %d (%.1f%%)",
        positive, positive / n_total * 100,
        negative, negative / n_total * 100,
    )

    # Build feature rows
    rows = []
    missing_features = 0

    for _, trade in trades_df.iterrows():
        ticker     = trade["ticker"]
        entry_date = pd.to_datetime(trade["entry_date"])

        # Load Parquet features at entry date
        parquet_features = load_features_at_date(ticker, entry_date)
        if not parquet_features:
            logger.debug(
                "No Parquet features for %s on %s — skipping",
                ticker, entry_date.date()
            )
            missing_features += 1
            continue

        # Trade-derived features
        trade_features = compute_trade_derived_features(trade)

        # Metadata (audit only)
        metadata = {
            "trade_id":           trade["trade_id"],
            "ticker":             ticker,
            "direction":          trade["direction"],
            "entry_date":         entry_date,
            "exit_date":          pd.to_datetime(trade["exit_date"]),
            "entry_price":        trade["entry_price"],
            "exit_price":         trade["exit_price"],
            "net_pnl":            trade["net_pnl"],
            "net_pnl_pct":        trade["net_pnl_pct"],
            "close_reason":       trade["close_reason"],
            "entry_source":       trade["entry_source"],
            "llm_conviction":     trade["llm_conviction"],
            "llm_signal_agreement": trade["llm_signal_agreement"],
            "llm_direction":      trade["llm_direction"],
            "llm_thesis_id":      trade["llm_thesis_id"],
        }

        # Label
        label = {"hit_target": int(trade["hit_target"])}

        row = {**metadata, **parquet_features, **trade_features, **label}
        rows.append(row)

    if missing_features > 0:
        logger.warning(
            "%d trades skipped — no matching Parquet features "
            "(ticker may not be in Nifty 50 feature set or date predates bhavcopy)",
            missing_features
        )

    if not rows:
        logger.error("No rows built — dataset is empty")
        return None

    df = pd.DataFrame(rows)
    df = encode_categoricals(df)

    logger.info(
        "Dataset built: %d rows, %d feature columns, %d metadata columns",
        len(df),
        len([c for c in ML_FEATURE_COLS if c in df.columns]),
        len(METADATA_COLS),
    )
    return df


def write_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    """Write full dataset, X-only, y-only, and summary report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Full dataset
    full_path = output_dir / "ml_dataset.parquet"
    df.to_parquet(full_path, index=False, engine="pyarrow", compression="snappy")
    logger.info("Full dataset → %s (%d rows)", full_path, len(df))

    # X — features only (all ML_FEATURE_COLS present in df + direction_encoded)
    x_cols = [c for c in ML_FEATURE_COLS if c in df.columns]
    if "direction_encoded" in df.columns:
        x_cols = ["direction_encoded"] + x_cols
    x_df = df[x_cols].copy()
    x_path = output_dir / "ml_dataset_X.parquet"
    x_df.to_parquet(x_path, index=False, engine="pyarrow", compression="snappy")
    logger.info("Features (X) → %s (%d cols)", x_path, len(x_cols))

    # y — label only
    y_path = output_dir / "ml_dataset_y.parquet"
    df[["trade_id", "hit_target"]].to_parquet(
        y_path, index=False, engine="pyarrow", compression="snappy"
    )
    logger.info("Labels (y) → %s", y_path)

    # Summary report
    report_path = output_dir / "ml_dataset_report.txt"
    n       = len(df)
    pos     = (df["hit_target"] == 1).sum()
    neg     = (df["hit_target"] == 0).sum()
    balance = pos / n if n > 0 else 0

    lines = [
        "=" * 60,
        "ML DATASET REPORT",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "── DATASET SUMMARY ──",
        f"  Total rows        : {n}",
        f"  hit_target = 1    : {pos} ({pos/n*100:.1f}%) — profitable",
        f"  hit_target = 0    : {neg} ({neg/n*100:.1f}%) — stopped/reversed",
        f"  Class balance     : {balance:.3f} (0.5 = perfectly balanced)",
        "",
        "── FEATURE COLUMNS (X) ──",
    ]
    for col in x_cols:
        null_count = df[col].isna().sum()
        lines.append(f"  {col:<25} nulls={null_count}")

    lines += [
        "",
        "── TICKER BREAKDOWN ──",
    ]
    for ticker, grp in df.groupby("ticker"):
        tp = (grp["hit_target"] == 1).sum()
        tn = (grp["hit_target"] == 0).sum()
        lines.append(
            f"  {ticker:<15} total={len(grp):3d}  "
            f"profitable={tp:3d}  stopped={tn:3d}  "
            f"win%={tp/len(grp)*100:.0f}%"
        )

    lines += [
        "",
        "── LLM AUDIT (metadata only — not used in training) ──",
        "  Distribution of LLM conviction on trades:",
    ]
    if "llm_conviction" in df.columns:
        for val, cnt in df["llm_conviction"].value_counts().items():
            lines.append(f"    {val}: {cnt} ({cnt/n*100:.1f}%)")

    lines += [
        "",
        "── READINESS ASSESSMENT ──",
    ]
    if n < 200:
        lines.append(
            f"  NOT READY: {n} trades — minimum 200 for initial training attempt"
        )
    elif n < 500:
        lines.append(
            f"  MARGINAL: {n} trades — usable but expect high variance. "
            "Target 500+ for reliable models."
        )
    else:
        lines.append(
            f"  READY: {n} trades — sufficient for initial ML training"
        )

    if abs(balance - 0.5) > 0.2:
        lines.append(
            f"  WARNING: class imbalance ({balance:.2f}) — "
            "use class_weight='balanced' or SMOTE when training"
        )

    lines.append("=" * 60)

    report_path.write_text("\n".join(lines))
    logger.info("Report → %s", report_path)
    print("\n" + "\n".join(lines))


async def main_async(db_path: str, min_trades: int, output_dir: Path) -> int:
    df = await build_dataset(db_path, min_trades)
    if df is None:
        return 1
    write_outputs(df, output_dir)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Export LLM-independent ML training dataset from trade history"
    )
    parser.add_argument(
        "--db", default="storage/trading_agent.db",
        help="Path to SQLite database (default: trading_agent.db)"
    )
    parser.add_argument(
        "--min-trades", type=int, default=50,
        help="Minimum labeled trades required to export (default: 50)"
    )
    parser.add_argument(
        "--output", default="data",
        help="Output directory (default: data/)"
    )
    args = parser.parse_args()

    db_path    = args.db
    output_dir = Path(args.output)

    if not Path(db_path).exists():
        logger.error("Database not found: %s", db_path)
        sys.exit(1)

    exit_code = asyncio.run(
        main_async(db_path, args.min_trades, output_dir)
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()