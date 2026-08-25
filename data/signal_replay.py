"""
data/signal_replay.py — Historical signal replay to validate entry condition edge.

Tests whether the deterministic price-action conditions your system uses
actually preceded profitable moves in Nifty 50 stocks historically.

This is NOT a full backtester — it does not simulate position sizing, costs,
or portfolio-level constraints. It answers one question:
    "When these conditions were met, did price move profitably over the next N days?"

Entry conditions tested (mirrors technical agent logic):
    LONG:
      - price above EMA20 AND EMA50 (uptrend confirmed)
      - RSI between 45 and 68 (momentum without overbought)
      - ADX > 22 with +DI > -DI (trending, bullish direction)
      - MACD histogram > 0 OR (histogram < 0 but rising from prior bar)
      - price in upper half of BB range (bb_pct_b > 0.5)

    SHORT:
      - price below EMA20 AND EMA50 (downtrend confirmed)
      - RSI between 32 and 55 (momentum without oversold)
      - ADX > 22 with -DI > +DI (trending, bearish direction)
      - MACD histogram < 0 OR (histogram > 0 but falling from prior bar)
      - price in lower half of BB range (bb_pct_b < 0.5)

Output:
    - Signal frequency per ticker and overall
    - Win rate at 5, 10, 20 day horizons
    - Average return when signal fires vs baseline (all days)
    - Best and worst performing tickers under this signal
    - Edge ratio: avg_win / avg_loss (>1.0 = positive edge)
    - Threshold suggestions if edge is weak

Usage:
    python data/signal_replay.py                        # all Nifty 50, both directions
    python data/signal_replay.py --tickers RELIANCE TCS # specific tickers
    python data/signal_replay.py --direction long        # long only
    python data/signal_replay.py --horizon 10            # specific horizon
    python data/signal_replay.py --from 2023-01-01       # date range
    python data/signal_replay.py --all-horizons          # test 5, 10, 20 days
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

FEATURES_DIR = Path("data/features")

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

# ── Entry condition thresholds ─────────────────────────────────────────────────
LONG_CONDITIONS = {
    "rsi_min":      45.0,
    "rsi_max":      68.0,
    "adx_min":      22.0,
    "bb_pct_b_min": 0.50,
}
SHORT_CONDITIONS = {
    "rsi_min":      32.0,
    "rsi_max":      55.0,
    "adx_min":      22.0,
    "bb_pct_b_max": 0.50,
}

# ── Exit simulation — mirrors orchestrator ATR multiplier defaults ─────────────
STOP_ATR_MULT   = 2.0
TARGET_ATR_MULT = 2.7


# ── Data loading ──────────────────────────────────────────────────────────────

def load_ticker(symbol):
    path = FEATURES_DIR / f"{symbol}.parquet"
    if not path.exists():
        logger.warning("%s: feature file not found", symbol)
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["min_history_ok"] == 1].copy()
    return df


# ── Signal conditions ─────────────────────────────────────────────────────────

def apply_long_signal(df):
    c = LONG_CONDITIONS
    macd_hist = df["macd_histogram"]
    macd_prev = macd_hist.shift(1)
    macd_ok = (macd_hist > 0) | ((macd_hist < 0) & (macd_hist > macd_prev))
    signal = (
        (df["price_above_ema20"] == 1) &
        (df["price_above_ema50"] == 1) &
        (df["rsi_14"] >= c["rsi_min"]) &
        (df["rsi_14"] <= c["rsi_max"]) &
        (df["adx_14"] >= c["adx_min"]) &
        (df["dmp_14"] > df["dmn_14"]) &
        macd_ok &
        (df["bb_pct_b"] >= c["bb_pct_b_min"])
    )
    return signal.fillna(False)


def apply_short_signal(df):
    c = SHORT_CONDITIONS
    macd_hist = df["macd_histogram"]
    macd_prev = macd_hist.shift(1)
    macd_ok = (macd_hist < 0) | ((macd_hist > 0) & (macd_hist < macd_prev))
    signal = (
        (df["price_above_ema20"] == 0) &
        (df["price_above_ema50"] == 0) &
        (df["rsi_14"] >= c["rsi_min"]) &
        (df["rsi_14"] <= c["rsi_max"]) &
        (df["adx_14"] >= c["adx_min"]) &
        (df["dmn_14"] > df["dmp_14"]) &
        macd_ok &
        (df["bb_pct_b"] <= c["bb_pct_b_max"])
    )
    return signal.fillna(False)


# ── Outcome simulation ────────────────────────────────────────────────────────

def simulate_outcomes(df, signal, direction, horizon):
    rows = []
    signal_idx = df.index[signal].tolist()

    for idx in signal_idx:
        entry_price = df.loc[idx, "close"]
        atr = df.loc[idx, "atr_14"]
        if pd.isna(atr) or atr <= 0 or entry_price <= 0:
            continue

        if direction == "long":
            stop   = entry_price - STOP_ATR_MULT * atr
            target = entry_price + TARGET_ATR_MULT * atr
        else:
            stop   = entry_price + STOP_ATR_MULT * atr
            target = entry_price - TARGET_ATR_MULT * atr

        stop_pct   = abs(entry_price - stop) / entry_price
        target_pct = abs(target - entry_price) / entry_price

        future = df.loc[idx + 1: idx + horizon]
        if future.empty:
            continue

        stop_hit = target_hit = False
        exit_price = future["close"].iloc[-1]

        for _, row in future.iterrows():
            price = row["close"]
            if direction == "long":
                if price <= stop:
                    stop_hit = True
                    exit_price = stop
                    break
                if price >= target:
                    target_hit = True
                    exit_price = target
                    break
            else:
                if price >= stop:
                    stop_hit = True
                    exit_price = stop
                    break
                if price <= target:
                    target_hit = True
                    exit_price = target
                    break

        raw_return = (
            (exit_price - entry_price) / entry_price if direction == "long"
            else (entry_price - exit_price) / entry_price
        )

        rows.append({
            "date":        df.loc[idx, "date"],
            "symbol":      df.loc[idx, "symbol"],
            "entry_price": round(entry_price, 2),
            "atr":         round(atr, 4),
            "stop":        round(stop, 2),
            "target":      round(target, 2),
            "stop_pct":    round(stop_pct * 100, 3),
            "target_pct":  round(target_pct * 100, 3),
            "raw_return":  round(raw_return * 100, 3),
            "outcome": (
                "target" if target_hit else
                "stop"   if stop_hit   else
                "open"
            ),
            "rsi":      round(df.loc[idx, "rsi_14"], 2),
            "adx":      round(df.loc[idx, "adx_14"], 2),
            "bb_pct_b": round(df.loc[idx, "bb_pct_b"], 3),
        })

    return pd.DataFrame(rows)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_edge_metrics(outcomes, direction, horizon):
    if outcomes.empty:
        return {}
    n      = len(outcomes)
    wins   = outcomes[outcomes["raw_return"] > 0]
    losses = outcomes[outcomes["raw_return"] <= 0]
    wr     = len(wins) / n
    avg_r  = outcomes["raw_return"].mean()
    avg_w  = wins["raw_return"].mean()   if len(wins)   > 0 else 0.0
    avg_l  = losses["raw_return"].mean() if len(losses) > 0 else 0.0
    er     = abs(avg_w / avg_l) if avg_l != 0 else float("inf")
    exp    = (avg_w * wr) + (avg_l * (1 - wr))

    return {
        "direction":       direction,
        "horizon_days":    horizon,
        "n_signals":       n,
        "win_rate":        round(wr * 100, 2),
        "avg_return_pct":  round(avg_r, 3),
        "avg_win_pct":     round(avg_w, 3),
        "avg_loss_pct":    round(avg_l, 3),
        "edge_ratio":      round(er, 3),
        "expectancy_pct":  round(exp, 3),
        "target_hit_pct":  round((outcomes["outcome"] == "target").sum() / n * 100, 1),
        "stop_hit_pct":    round((outcomes["outcome"] == "stop").sum() / n * 100, 1),
        "open_exit_pct":   round((outcomes["outcome"] == "open").sum() / n * 100, 1),
        "best_trade_pct":  round(outcomes["raw_return"].max(), 3),
        "worst_trade_pct": round(outcomes["raw_return"].min(), 3),
    }


def compute_baseline(df, horizon):
    col = f"fwd_return_{horizon}d"
    if col not in df.columns:
        return {}
    fwd = df[col].dropna() * 100
    return {
        "baseline_avg_return_pct": round(fwd.mean(), 3),
        "baseline_win_rate":       round((fwd > 0).mean() * 100, 2),
    }


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(all_outcomes, per_ticker, direction, horizon, baseline,
                 date_from, date_to):
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"  SIGNAL REPLAY REPORT")
    print(f"  Direction : {direction.upper()}")
    print(f"  Horizon   : {horizon} trading days")
    print(f"  Period    : "
          f"{date_from.date() if date_from else 'all'} → "
          f"{date_to.date() if date_to else 'all'}")
    print(f"  Stop      : {STOP_ATR_MULT}× ATR  |  "
          f"Target: {TARGET_ATR_MULT}× ATR")
    print(sep)

    if all_outcomes.empty:
        print("  No signals found matching entry conditions.")
        print(sep)
        return

    m = compute_edge_metrics(all_outcomes, direction, horizon)

    print(f"\n── AGGREGATE ({m['n_signals']} signals, all tickers) ──")
    print(f"  Win rate       : {m['win_rate']}%")
    print(f"  Avg return     : {m['avg_return_pct']:+.3f}%")
    print(f"  Avg win        : {m['avg_win_pct']:+.3f}%")
    print(f"  Avg loss       : {m['avg_loss_pct']:+.3f}%")
    print(f"  Edge ratio     : {m['edge_ratio']:.3f}  "
          f"({'✓ positive' if m['edge_ratio'] > 1.0 else '✗ negative'})")
    print(f"  Expectancy     : {m['expectancy_pct']:+.3f}% per trade")
    print(f"  Target hit     : {m['target_hit_pct']}%")
    print(f"  Stop hit       : {m['stop_hit_pct']}%")
    print(f"  Open at horizon: {m['open_exit_pct']}%")
    print(f"  Best / Worst   : {m['best_trade_pct']:+.3f}% / "
          f"{m['worst_trade_pct']:+.3f}%")

    if baseline:
        lift = m["avg_return_pct"] - baseline["baseline_avg_return_pct"]
        print(f"\n── VS BASELINE (random entry) ──")
        print(f"  Baseline avg   : {baseline['baseline_avg_return_pct']:+.3f}%")
        print(f"  Baseline win%  : {baseline['baseline_win_rate']}%")
        print(f"  Signal lift    : {lift:+.3f}%  "
              f"({'✓' if lift > 0 else '✗'})")

    # Per-ticker table
    ticker_rows = []
    for sym, out in per_ticker.items():
        if out is None or out.empty:
            continue
        tm = compute_edge_metrics(out, direction, horizon)
        if not tm:
            continue
        ticker_rows.append({
            "Ticker":    sym,
            "Signals":   tm["n_signals"],
            "Win%":      tm["win_rate"],
            "AvgRet%":   tm["avg_return_pct"],
            "EdgeRatio": tm["edge_ratio"],
            "Expect%":   tm["expectancy_pct"],
        })

    if ticker_rows:
        tdf = pd.DataFrame(ticker_rows).sort_values("AvgRet%", ascending=False)
        print(f"\n── TOP 10 TICKERS ──")
        print(tdf.head(10).to_string(index=False))
        print(f"\n── BOTTOM 5 TICKERS ──")
        print(tdf.tail(5).to_string(index=False))

    # Verdict
    exp = m["expectancy_pct"]
    er  = m["edge_ratio"]
    wr  = m["win_rate"]
    print(f"\n── EDGE ASSESSMENT ──")
    if exp > 0.3 and er > 1.2 and wr > 52:
        verdict = "STRONG EDGE — conditions are historically predictive"
    elif exp > 0.0 and er > 1.0:
        verdict = "MARGINAL EDGE — conditions show slight advantage"
    elif exp > -0.2:
        verdict = "NO CLEAR EDGE — conditions not predictive at this horizon"
    else:
        verdict = "NEGATIVE EDGE — conditions historically precede losses"
    print(f"  {verdict}")

    if er < 1.0:
        print("  → Tighten conditions: raise ADX minimum to 28+, "
              "narrow RSI range")
    if m["stop_hit_pct"] > 45:
        print(f"  → Stop too tight: raise multiplier from "
              f"{STOP_ATR_MULT}× to 2.0×")
    if m["target_hit_pct"] < 20 and wr > 50:
        print(f"  → Target may be too ambitious: lower from "
              f"{TARGET_ATR_MULT}× to 2.0×")

    print(f"\n{sep}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_replay(tickers, direction, horizon, date_from, date_to):
    all_outcomes = []
    per_ticker   = {}
    baselines    = []

    for symbol in tickers:
        df = load_ticker(symbol)
        if df is None or df.empty:
            continue
        if date_from:
            df = df[df["date"] >= date_from]
        if date_to:
            df = df[df["date"] <= date_to]
        if df.empty:
            continue

        signal = apply_long_signal(df) if direction == "long" \
            else apply_short_signal(df)

        logger.debug("%s: %d %s signals", symbol, signal.sum(), direction)

        if signal.sum() == 0:
            per_ticker[symbol] = pd.DataFrame()
            continue

        outcomes = simulate_outcomes(df, signal, direction, horizon)
        per_ticker[symbol] = outcomes
        if not outcomes.empty:
            all_outcomes.append(outcomes)

        bl = compute_baseline(df, horizon)
        if bl:
            baselines.append(bl)

    combined = (
        pd.concat(all_outcomes, ignore_index=True)
        if all_outcomes else pd.DataFrame()
    )

    baseline = {}
    if baselines:
        baseline = {
            "baseline_avg_return_pct": round(
                np.mean([b["baseline_avg_return_pct"] for b in baselines]), 3
            ),
            "baseline_win_rate": round(
                np.mean([b["baseline_win_rate"] for b in baselines]), 2
            ),
        }

    print_report(combined, per_ticker, direction, horizon,
                 baseline, date_from, date_to)

    if not combined.empty:
        out_path = Path("data") / f"signal_replay_{direction}_{horizon}d.csv"
        combined.to_csv(out_path, index=False)
        logger.info("Raw outcomes saved → %s", out_path)


def main():
    parser = argparse.ArgumentParser(
        description="Signal replay — validate historical edge of entry conditions"
    )
    parser.add_argument("--tickers", nargs="+", metavar="TICKER")
    parser.add_argument(
        "--direction", choices=["long", "short", "both"], default="both"
    )
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--from", dest="date_from", metavar="YYYY-MM-DD")
    parser.add_argument("--to",   dest="date_to",   metavar="YYYY-MM-DD")
    parser.add_argument("--all-horizons", action="store_true")
    args = parser.parse_args()

    if not FEATURES_DIR.exists():
        logger.error(
            "Features directory not found. Run data/bhavcopy_loader.py first."
        )
        sys.exit(1)

    tickers    = [t.upper() for t in args.tickers] if args.tickers else NIFTY50_TICKERS
    date_from  = pd.Timestamp(args.date_from) if args.date_from else None
    date_to    = pd.Timestamp(args.date_to)   if args.date_to   else None
    horizons   = [5, 10, 20] if args.all_horizons else [args.horizon]
    directions = ["long", "short"] if args.direction == "both" else [args.direction]

    logger.info(
        "Signal replay: %d tickers | direction=%s | horizon(s)=%s",
        len(tickers), args.direction, horizons
    )

    for direction in directions:
        for horizon in horizons:
            run_replay(tickers, direction, horizon, date_from, date_to)


if __name__ == "__main__":
    main()