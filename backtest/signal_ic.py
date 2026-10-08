"""
backtest/signal_ic.py — Does ANY feature in the warehouse predict forward returns?

The standard first step of signal research, run before building any trade rules:
  1. For every feature and horizon (5/10/20 trading days), compute the cross-sectional
     rank correlation (information coefficient, IC) between the feature at the close of day t
     and the forward return realised from the NEXT open (no lookahead, executable).
     Cross-sectional means each day compares stocks against each other, so market direction
     is removed: this measures stock SELECTION only.
  2. Test mean IC with a Newey-West t-statistic (overlapping forward windows make daily
     ICs autocorrelated; the lag equals the horizon).
  3. Correct for the number of tests (Benjamini-Hochberg false-discovery rate, q <= 0.05).
  4. Confirm survivors on a HOLDOUT of the last 252 trading days that was never used for
     selection, with an embargo so no discovery forward window overlaps it.

A feature "survives" only if it passes the FDR test on discovery data AND keeps its sign
with p <= 0.05 on the holdout. The spread column (top quintile minus bottom quintile, per
holding period) shows the effect size; compare it to round-trip costs of ~0.3-0.5%.

Run from the repo root:
    python -m backtest.signal_ic
"""
import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.engine import data_quality_report, load_universe
from data.signal_replay import NIFTY50_TICKERS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("signal_ic")

FEATURES_DIR = Path("data/features")
RESULTS_DIR = Path("backtest/results")
SEP = "=" * 78
FDR_Q = 0.05


def parse_args():
    ap = argparse.ArgumentParser(description="Cross-sectional IC scan with FDR and holdout")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 20])
    ap.add_argument("--holdout-days", type=int, default=252)
    ap.add_argument("--min-names", type=int, default=30,
                    help="minimum stocks with valid data on a date for its IC to count")
    ap.add_argument("--allow-dirty", action="store_true")
    return ap.parse_args()


def ticker_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Scale-free features from one ticker's warehouse frame (date-indexed). Causal only."""
    c = df["close"]
    return {
        "ret_1d": df["return_1d"],
        "ret_5d": c.pct_change(5),
        "ret_10d": c.pct_change(10),
        "ret_20d": c.pct_change(20),
        "mom_12_1": c.shift(21) / c.shift(252) - 1.0,
        "dist_52w_high": c / c.rolling(252).max() - 1.0,
        "vol_60d": df["return_1d"].rolling(60).std(),
        "dist_ema20": c / df["ema_20"] - 1.0,
        "dist_ema50": c / df["ema_50"] - 1.0,
        "ema20_vs_ema50": df["ema_20"] / df["ema_50"] - 1.0,
        "ema20_slope_5d": df["ema_20"].pct_change(5),
        "rsi_14": df["rsi_14"],
        "macd_pct": df["macd_line"] / c,
        "macd_hist_pct": df["macd_histogram"] / c,
        "atr_pct": df["atr_14"] / c,
        "bb_pct_b": df["bb_pct_b"],
        "bb_width": df["bb_width"],
        "adx_14": df["adx_14"],
        "di_diff": df["dmp_14"] - df["dmn_14"],
        "volume_ratio": df["volume_ratio"],
        "turnover_ratio": df["turnover"] / df["turnover_sma_20"],
    }


def forward_return(df: pd.DataFrame, h: int) -> pd.Series:
    """Executable forward return: buy at the next open, mark at the close h days after the signal."""
    return df["close"].shift(-h) / df["open"].shift(-1) - 1.0


def ic_series(x: pd.DataFrame, y: pd.DataFrame, min_names: int) -> pd.Series:
    """Daily cross-sectional Spearman IC between wide frames (dates x tickers)."""
    xv, yv = x.where(y.notna()), y.where(x.notna())
    rx, ry = xv.rank(axis=1), yv.rank(axis=1)
    rxc, ryc = rx.sub(rx.mean(axis=1), axis=0), ry.sub(ry.mean(axis=1), axis=0)
    ic = (rxc * ryc).sum(axis=1) / np.sqrt((rxc ** 2).sum(axis=1) * (ryc ** 2).sum(axis=1))
    return ic[xv.notna().sum(axis=1) >= min_names].dropna()


def quintile_spread(x: pd.DataFrame, y: pd.DataFrame, min_names: int) -> float:
    """Mean over dates of (top-quintile mean fwd return - bottom-quintile mean fwd return)."""
    xv, yv = x.where(y.notna()), y.where(x.notna())
    pct = xv.rank(axis=1, pct=True)
    spread = yv.where(pct > 0.8).mean(axis=1) - yv.where(pct <= 0.2).mean(axis=1)
    return float(spread[xv.notna().sum(axis=1) >= min_names].mean())


def newey_west_t(x: np.ndarray, lags: int) -> float:
    n = len(x)
    if n < lags + 20:
        return float("nan")
    xm = x - x.mean()
    s = (xm @ xm) / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (xm[k:] @ xm[:-k]) / n
    return float(x.mean() / math.sqrt(s / n)) if s > 0 else float("nan")


def p_from_t(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else float("nan")


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaN p-values stay NaN."""
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    ranked = p[order] * len(ok) / np.arange(1, len(ok) + 1)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def main():
    args = parse_args()
    frames = load_universe(NIFTY50_TICKERS, FEATURES_DIR)
    if not frames:
        logger.error("No feature files loaded. Run from the repo root.")
        sys.exit(1)
    warnings, extreme_days = data_quality_report(frames)
    if extreme_days and not args.allow_dirty:
        print("DATA QUALITY WARNINGS:")
        for w in warnings:
            print("  -", w)
        print("INVALID: unadjusted corporate actions in the data. Fix them, or use --allow-dirty.")
        sys.exit(1)

    indexed = {t: f.set_index("date") for t, f in frames.items()}
    feats: dict[str, dict[str, pd.Series]] = {}
    for t, f in indexed.items():
        for name, s in ticker_features(f).items():
            feats.setdefault(name, {})[t] = s
    wide = {n: pd.concat(d, axis=1).sort_index().replace([np.inf, -np.inf], np.nan)
            for n, d in feats.items()}
    calendar = next(iter(wide.values())).index
    n_dates = len(calendar)

    rows = []
    for h in args.horizons:
        y = pd.concat({t: forward_return(f, h) for t, f in indexed.items()}, axis=1).sort_index()
        cut = n_dates - args.holdout_days            # first holdout position
        disc_end = calendar[cut - 1 - h]             # embargo: discovery windows end before the holdout
        hold_start = calendar[cut]
        for name, x in wide.items():
            ic = ic_series(x, y, args.min_names)
            disc, hold = ic[ic.index <= disc_end], ic[ic.index >= hold_start]
            t_d, t_h = newey_west_t(disc.to_numpy(), h), newey_west_t(hold.to_numpy(), h)
            rows.append({
                "feature": name, "h": h, "n_disc": len(disc),
                "ic_disc": disc.mean(), "t_disc": t_d, "p_disc": p_from_t(t_d),
                "ic_hold": hold.mean(), "t_hold": t_h, "p_hold": p_from_t(t_h),
                "spread_pct": quintile_spread(x, y, args.min_names) * 100,
            })

    res = pd.DataFrame(rows)
    res["q_disc"] = bh_qvalues(res["p_disc"].to_numpy())
    res["survives"] = ((res["q_disc"] <= FDR_Q) & (np.sign(res["ic_disc"]) == np.sign(res["ic_hold"]))
                       & (res["p_hold"] <= 0.05))
    res = res.reindex(res["t_disc"].abs().sort_values(ascending=False).index)

    n_tests = int(res["p_disc"].notna().sum())
    print(f"{SEP}\n  SIGNAL IC SCAN — {len(frames)} tickers, {calendar[0].date()} -> {calendar[-1].date()}")
    print(f"  {len(wide)} features x {len(args.horizons)} horizons = {n_tests} tests | FDR q <= {FDR_Q} | "
          f"holdout = last {args.holdout_days} trading days (embargoed)\n{SEP}")
    show = res.head(15)[["feature", "h", "ic_disc", "t_disc", "q_disc", "ic_hold", "p_hold",
                         "spread_pct", "survives"]].copy()
    print("Top 15 by |t| on discovery data:")
    print(show.round(4).to_string(index=False))

    naive = int((res["p_disc"] < 0.05).sum())
    print(f"\n  Uncorrected p<0.05 on discovery: {naive} of {n_tests} (pure noise would give ~{n_tests * 0.05:.0f})")
    print(f"  Pass FDR on discovery: {int((res['q_disc'] <= FDR_Q).sum())}")
    survivors = res[res["survives"]]
    print(f"  SURVIVE discovery FDR + holdout confirmation: {len(survivors)}")
    if len(survivors):
        print(survivors[["feature", "h", "ic_disc", "ic_hold", "spread_pct"]].round(4).to_string(index=False))
        print("  A survivor is a lead, not proof. Check the spread against costs (~0.3-0.5% round trip)"
              "\n  and survivorship in the universe before building anything on it.")
    else:
        print("  No feature shows stock-selection skill that survives multiple-testing correction and the holdout.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS_DIR / "ic_scan.csv", index=False)
    print(f"  Full table: {RESULTS_DIR / 'ic_scan.csv'}\n{SEP}")


if __name__ == "__main__":
    main()
