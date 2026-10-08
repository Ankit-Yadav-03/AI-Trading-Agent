"""
backtest/run_t21.py — T2.1 mechanical-baseline backtest runner.

Run from the repo root:
    python -m backtest.run_t21                       # variants A and B
    python -m backtest.run_t21 --variants A          # one variant
    python -m backtest.run_t21 --replay-window 2021-08-01 2026-09-30

Evaluates the pre-declared pass/fail criteria (C1-C8) on:
  - signal level: every trade sized against the full starting capital, no
    concurrency limits (statistical power, isolates signal quality), and
  - portfolio level: capital-constrained simulation (realism).

Every run is appended to backtest/results/variant_log.csv; the number of distinct
variants/parameter sets ever run sets the Bonferroni-adjusted CI level. Re-running
with tweaked parameters counts as a new variant — that is the point.
"""
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.engine import (Params, composite_index, composite_regime, data_quality_report,
                             load_universe, price_signal_level, run_portfolio,
                             simulate_ticker)
from backtest.signals import VARIANTS
from backtest.stats import (bootstrap_mean_ci, cluster_bootstrap_mean_ci,
                            equity_metrics, trade_metrics, window_max_drawdown)
from config import settings
from cost_model.india_cost_model import IndiaCostModel
from data.signal_replay import NIFTY50_TICKERS
from market_data.fundamentals_screener import _NSE_SECTOR_MAP

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("t21")

FEATURES_DIR = Path("data/features")
RESULTS_DIR = Path("backtest/results")
VARIANT_BUDGET = 3
FOLD_MONTHS = 6
MIN_FOLD_TRADES = 10
MIN_REGIME_TRADES = 30
SEP = "=" * 78

# Criteria thresholds (spec §1) — C5 is the user's decision, passed via --max-dd
C1_MIN_TRADES = 200
C4_MIN_POSITIVE_FOLD_SHARE = 0.60
C6_MIN_CALMAR = 1.0
STRESS_MULT = 1.25


def parse_args():
    ap = argparse.ArgumentParser(description="T2.1 mechanical baseline backtest")
    ap.add_argument("--variants", nargs="+", default=["A", "B"], choices=sorted(VARIANTS))
    ap.add_argument("--capital", type=float, default=settings.PAPER_INITIAL_CAPITAL)
    ap.add_argument("--max-dd", type=float, default=0.15, help="C5 limit as a fraction")
    ap.add_argument("--stop-mult", type=float, default=2.0)
    ap.add_argument("--target-mult", type=float, default=3.6)
    ap.add_argument("--max-hold", type=int, default=20)
    ap.add_argument("--risk-pct", type=float, default=0.01)
    ap.add_argument("--max-pos-pct", type=float, default=0.20)
    ap.add_argument("--max-per-sector", type=int, default=2)
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--dp-charge", type=float, default=15.93)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--allow-dirty", action="store_true",
                    help="print a verdict even though unacknowledged >25%% single-day moves "
                         "(likely unadjusted splits) exist. Results are then UNRELIABLE.")
    ap.add_argument("--replay-window", nargs=2, metavar=("FROM", "TO"),
                    help="date range signal_replay.py was run on; folds overlapping it "
                         "are flagged in-sample. Omit if unknown (all folds flagged).")
    return ap.parse_args()


def build_params(a) -> Params:
    return Params(
        capital=a.capital, stop_mult=a.stop_mult, target_mult=a.target_mult,
        max_hold=a.max_hold, risk_pct=a.risk_pct, max_pos_pct=a.max_pos_pct,
        max_positions=settings.MAX_OPEN_POSITIONS, max_per_sector=a.max_per_sector,
        max_sector_conc=settings.MAX_SECTOR_CONCENTRATION,
        slippage=a.slippage_bps / 10_000.0, dp_charge=a.dp_charge,
    )


def log_variant(variant: str, p: Params) -> int:
    """Append this run to the variant log; return distinct variants/param sets ever run."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "variant_log.csv"
    row = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"), "variant": variant,
        "stop_mult": p.stop_mult, "target_mult": p.target_mult, "max_hold": p.max_hold,
    }])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    log = pd.read_csv(path)
    return len(log.drop_duplicates(["variant", "stop_mult", "target_mult", "max_hold"]))


def make_folds(entry_dates: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start, end = entry_dates.min(), entry_dates.max()
    edges = [start]
    while edges[-1] <= end:
        edges.append(edges[-1] + pd.DateOffset(months=FOLD_MONTHS))
    return list(zip(edges[:-1], edges[1:]))


def fmt(x, spec=".3f"):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


def print_fold_table(trades, folds, curve, replay_window, n_boot):
    rows = []
    for k, (s, e) in enumerate(folds, 1):
        sub = trades[(trades["entry_date"] >= s) & (trades["entry_date"] < e)]
        m = trade_metrics(sub)
        lo, hi = (bootstrap_mean_ci(sub["r_net"].to_numpy(), 0.05, min(n_boot, 2000))
                  if m["n"] >= MIN_FOLD_TRADES else (np.nan, np.nan))
        contaminated = (replay_window is None
                        or (s <= replay_window[1] and e >= replay_window[0]))
        rows.append({
            "fold": k, "start": s.date(), "end": e.date(), "n": m["n"],
            "win%": fmt(m["win_rate"], ".1f"), "expR": fmt(m["exp_r"]),
            "CI95_lo": fmt(lo), "CI95_hi": fmt(hi),
            "maxDD%": fmt(window_max_drawdown(curve, s, e) * 100, ".1f"),
            "replay_overlap": "YES" if contaminated else "no",
        })
    print(pd.DataFrame(rows).to_string(index=False))


def evaluate_variant(variant, valid, regime, bench, closes, cm, p, args, replay_window, dirty):
    print(f"\n{SEP}\n  VARIANT {variant}   (stop {p.stop_mult}x ATR | target {p.target_mult}x ATR | "
          f"max hold {p.max_hold}d | capital Rs {p.capital:,.0f})\n{SEP}")
    if variant == "B":
        print("  NOTE: variant B thresholds came from signal replay on this same warehouse —")
        print("        results are in-sample by construction, not evidence of edge.")

    signal_fn = VARIANTS[variant]
    raw_rows, censored = [], 0
    for t, df in valid.items():
        trades, c = simulate_ticker(df, signal_fn(df), t, p)
        raw_rows += trades
        censored += c
    if not raw_rows:
        print("  No trades generated. Nothing to evaluate.")
        return "NO DATA"
    raw = pd.DataFrame(raw_rows)

    priced = price_signal_level(raw, cm, p)
    priced["regime"] = priced["signal_date"].map(regime).fillna("unknown")
    priced["month"] = priced["entry_date"].dt.to_period("M").astype(str)

    n_variants = log_variant(variant, p)
    alpha = 0.05 / max(n_variants, 1)
    conf = (1 - alpha) * 100

    port_trades, curve, traded = run_portfolio(raw, closes, _NSE_SECTOR_MAP, cm, p)
    if curve.empty:
        print("  Portfolio simulation produced no equity curve.")
        return "NO DATA"
    em = equity_metrics(curve, p.capital, traded)
    m = trade_metrics(priced)

    stressed = price_signal_level(raw, cm, p, mult=STRESS_MULT)
    stress_exp = float(stressed["r_net"].mean()) if not stressed.empty else float("nan")

    lo_t, hi_t = bootstrap_mean_ci(priced["r_net"].to_numpy(), alpha, args.n_boot)
    lo_c, hi_c = cluster_bootstrap_mean_ci(
        priced["r_net"].to_numpy(), priced["month"].to_numpy(), alpha, args.n_boot)

    # ── Aggregate ──
    oversized = priced["risk_pct_actual"] > p.risk_pct * 1.5
    print(f"\n── SIGNAL LEVEL (n={m['n']}; {censored} censored at data end) ──")
    print(f"  Oversized-risk trades (live 1-share minimum, actual risk > 1.5x intended): "
          f"{int(oversized.sum())} ({oversized.mean() * 100:.1f}%), max actual risk "
          f"{priced['risk_pct_actual'].max() * 100:.1f}% of capital")
    print(f"  Win rate        : {m['win_rate']:.1f}%")
    print(f"  Net expectancy  : {m['exp_r']:+.3f} R   |   Rs {m['exp_inr']:+.1f} per trade")
    print(f"  Avg win / loss  : {m['avg_win_r']:+.3f} R / {m['avg_loss_r']:+.3f} R   "
          f"(profit factor {fmt(m['profit_factor'], '.2f')})")
    print(f"  {conf:.1f}% CI (trade bootstrap)  : [{fmt(lo_t)}, {fmt(hi_t)}] R")
    print(f"  {conf:.1f}% CI (month cluster)    : [{fmt(lo_c)}, {fmt(hi_c)}] R")
    print(f"  (CI level adjusted for {n_variants} variant(s)/param set(s) ever run; budget {VARIANT_BUDGET})")

    print("\n── EXIT REASONS ──")
    print((priced["reason"].value_counts(normalize=True) * 100).round(1).to_string())

    gross_per = priced["gross_pnl"].mean()
    fric_per = priced["friction"].mean()
    print("\n── COST DRAG ──")
    print(f"  Gross expectancy Rs {gross_per:+.1f}/trade | friction Rs {fric_per:.1f}/trade | "
          f"net Rs {m['exp_inr']:+.1f}/trade")
    print(f"  Flat DP charge share of friction: {priced['dp_share'].mean() / fric_per * 100:.1f}%")
    print(f"  Cost stress (+{(STRESS_MULT - 1) * 100:.0f}%): expectancy {fmt(stress_exp)} R")

    # ── Folds ──
    folds = make_folds(priced["entry_date"])
    print(f"\n── FOLDS ({FOLD_MONTHS}-month sequential out-of-time, by entry date; "
          f"CI shown only for n>={MIN_FOLD_TRADES}) ──")
    print_fold_table(priced, folds, curve, replay_window, args.n_boot)
    eligible = positive = 0
    for s, e in folds:
        sub = priced[(priced["entry_date"] >= s) & (priced["entry_date"] < e)]
        if len(sub) >= MIN_FOLD_TRADES:
            eligible += 1
            positive += int(sub["r_net"].mean() > 0)
    pos_share = positive / eligible if eligible else float("nan")

    # ── Regime / ticker ──
    print(f"\n── BY REGIME (composite-universe proxy; act only on n>={MIN_REGIME_TRADES}) ──")
    rows = []
    for reg, sub in priced.groupby("regime"):
        rm = trade_metrics(sub)
        rows.append({"regime": reg, "n": rm["n"], "win%": fmt(rm["win_rate"], ".1f"),
                     "expR": fmt(rm["exp_r"]),
                     "actionable": "yes" if rm["n"] >= MIN_REGIME_TRADES else "NO (n too small)"})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n── BY TICKER (sorted by net Rs) ──")
    tk = priced.groupby("ticker").agg(n=("r_net", "size"), win_pct=("r_net", lambda x: (x > 0).mean() * 100),
                                      expR=("r_net", "mean"), net_inr=("net_pnl", "sum")
                                      ).sort_values("net_inr", ascending=False)
    print(tk.round(2).head(10).to_string())
    print("  ...")
    print(tk.round(2).tail(5).to_string())
    total = tk["net_inr"].sum()
    top5 = tk["net_inr"].head(5).sum()
    print(f"  Top-5 tickers net Rs {top5:+,.0f} vs all {len(tk)} tickers net Rs {total:+,.0f}"
          f"{'  <- the rest of the universe loses money: edge is concentrated' if top5 > total > 0 else ''}")

    # ── Portfolio ──
    print(f"\n── PORTFOLIO LEVEL (capital Rs {p.capital:,.0f}, max {p.max_positions} positions, "
          f"{p.max_per_sector}/sector) ──")
    print(f"  Trades taken    : {len(port_trades)} of {len(raw)} signals "
          f"({len(raw) - len(port_trades)} blocked by cash/position/sector limits)")
    print(f"  Total return    : {em['total_return'] * 100:+.1f}%   CAGR {fmt(em['cagr'] * 100, '.1f')}%")
    print(f"  Max drawdown    : {em['max_dd'] * 100:.1f}%   Sharpe {fmt(em['sharpe'], '.2f')}   "
          f"Calmar {fmt(em['calmar'], '.2f')}   Turnover {fmt(em['turnover'], '.1f')}x/yr")
    taken_keys = set(zip(port_trades["ticker"], port_trades["entry_date"]))
    blocked = priced[[(t, d) not in taken_keys
                      for t, d in zip(priced["ticker"], priced["entry_date"])]]
    print(f"  Taken trades    : n={len(port_trades)}, mean {port_trades['r_net'].mean():+.3f} R (portfolio sizing)")
    print(f"  Blocked signals : n={len(blocked)}, mean {blocked['r_net'].mean():+.3f} R (signal-level sizing)")
    window = bench[(bench.index >= curve.index[0]) & (bench.index <= curve.index[-1])]
    bench_dd = float((window / window.cummax() - 1.0).min())
    print(f"  Benchmark (equal-weight universe buy&hold, same dates; survivorship-flattered): "
          f"{(window.iloc[-1] / window.iloc[0] - 1) * 100:+.1f}%, max drawdown {bench_dd * 100:.1f}%")

    # ── Verdict ──
    ci_ok = (not np.isnan(lo_t) and lo_t > 0) and (not np.isnan(lo_c) and lo_c > 0)
    checks = [
        ("C1 trades >= %d" % C1_MIN_TRADES, m["n"] >= C1_MIN_TRADES, f"n={m['n']}"),
        ("C2 net expectancy > 0 (signal AND portfolio)",
         m["exp_r"] > 0 and em["total_return"] > 0,
         f"{m['exp_r']:+.3f} R, portfolio {em['total_return'] * 100:+.1f}%"),
        ("C3 CI lower bound > 0 (both bootstraps)", ci_ok, f"[{fmt(lo_t)}, {fmt(lo_c)}]"),
        ("C4 >= %.0f%% of folds positive" % (C4_MIN_POSITIVE_FOLD_SHARE * 100),
         eligible > 0 and pos_share >= C4_MIN_POSITIVE_FOLD_SHARE, f"{positive}/{eligible} folds"),
        ("C5 max drawdown <= %.0f%%" % (args.max_dd * 100), abs(em["max_dd"]) <= args.max_dd,
         f"{em['max_dd'] * 100:.1f}%"),
        ("C6 Calmar >= %.1f" % C6_MIN_CALMAR, em["calmar"] >= C6_MIN_CALMAR, fmt(em["calmar"], ".2f")),
        ("C7 survives +25% costs", stress_exp >= 0, f"{fmt(stress_exp)} R"),
    ]
    print(f"\n── CRITERIA ──")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<48} {detail}")
    passed = all(ok for _, ok, _ in checks)
    clean_folds = replay_window is not None and any(
        not (s <= replay_window[1] and e >= replay_window[0]) for s, e in folds)
    if dirty and not args.allow_dirty:
        print("\n  VERDICT: INVALID — unadjusted corporate actions in the data (see warnings).")
        print("           Fix the warehouse and rerun. Use --allow-dirty only to inspect mechanics.")
        verdict = "INVALID"
    else:
        verdict = "PASS" if passed else "FAIL"
        print(f"\n  VERDICT: {verdict}"
              + ("  (UNRELIABLE: dirty data)" if dirty else "")
              + ("  — PROVISIONAL: no fold is free of replay overlap; shadow mode must confirm."
                 if passed and not clean_folds else ""))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    priced.to_csv(RESULTS_DIR / f"t21_{variant}_trades.csv", index=False)
    curve.rename("equity").to_csv(RESULTS_DIR / f"t21_{variant}_equity.csv")
    return verdict


def main():
    args = parse_args()
    p = build_params(args)
    replay_window = (tuple(pd.Timestamp(d) for d in args.replay_window)
                     if args.replay_window else None)

    if not FEATURES_DIR.exists():
        logger.error("Features directory %s not found. Run from the repo root.", FEATURES_DIR)
        sys.exit(1)

    frames = load_universe(NIFTY50_TICKERS, FEATURES_DIR)
    if not frames:
        logger.error("No feature files loaded.")
        sys.exit(1)

    print(SEP)
    print(f"  T2.1 BASELINE — {len(frames)} tickers, "
          f"{min(f['date'].min() for f in frames.values()).date()} -> "
          f"{max(f['date'].max() for f in frames.values()).date()}")
    print("  Biases: survivorship (today's Nifty 50), regime from composite proxy (no NIFTY series),")
    print("  entry at next open (live uses limit orders), DP charge/slippage/sizing are PROPOSED.")
    if replay_window is None:
        print("  Replay window not given: ALL folds treated as in-sample for the 2.0x ATR stop.")
    print(SEP)

    warnings, extreme_days = data_quality_report(frames)
    dirty = extreme_days > 0
    if warnings:
        print("DATA QUALITY WARNINGS:")
        for w in warnings:
            print("  -", w)

    valid = {t: f[f["min_history_ok"] == 1].reset_index(drop=True) for t, f in frames.items()}
    valid = {t: f for t, f in valid.items() if not f.empty}
    closes = {t: f.set_index("date")["close"] for t, f in frames.items()}
    bench = composite_index(frames)
    regime = composite_regime(bench)
    cm = IndiaCostModel()

    results = {v: evaluate_variant(v, valid, regime, bench, closes, cm, p, args, replay_window, dirty)
               for v in args.variants}
    print(f"\n{SEP}\n  SUMMARY: " + " | ".join(
        f"{v}={r}" for v, r in results.items())
        + f"\n{SEP}")


if __name__ == "__main__":
    main()