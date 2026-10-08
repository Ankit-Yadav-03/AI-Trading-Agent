"""
backtest/momentum.py — Variant C: monthly cross-sectional momentum (the last variant slot).

Pre-declared, frozen rules (literature defaults, not tuned on this warehouse):
  - Signal: 12-1 momentum = close[t-21] / close[t-252] - 1, ranked across the universe at
    the last trading day of each month, using adjusted closes known at that close.
  - Execution: next trading day's OPEN (no lookahead).
  - Hold up to TOP_N (10) names, equal target weight = equity / TOP_N. Buy only from the
    top HOLD_RANK (20) names that are affordable (at least one share fits the target weight
    and the 10% cash buffer from risk/rules.py). Unaffordable names are skipped, so at small
    capital cash is left idle — reported as "average invested".
  - Hysteresis: a holding is sold only when its rank falls outside HOLD_RANK (20); held
    positions are never trimmed or topped up. This is what keeps turnover (and the flat DP
    charge) low.
  - Costs: IndiaCostModel + DP charge per sell + slippage per side. Tax excluded, as in T2.1.

Changing any of these numbers makes a NEW variant: it is logged and tightens the CI.

Run from the repo root:
    python -m backtest.momentum --capital 50000 --max-dd 0.15
"""
import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.engine import (Params, composite_index, data_quality_report,
                             entry_fill_cost, exit_fill_cost, load_universe)
from backtest.stats import bootstrap_mean_ci, equity_metrics
from config import settings
from cost_model.india_cost_model import IndiaCostModel
from data.signal_replay import NIFTY50_TICKERS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("momentum")

FEATURES_DIR = Path("data/features")
RESULTS_DIR = Path("backtest/results")
SEP = "=" * 78
STRESS_MULT = 1.25
FOLD_MONTHS = 6
MIN_REBALANCES = 36
MIN_ACTIVE_FOLDS_POSITIVE = 0.60
MIN_CALMAR = 1.0


@dataclass(frozen=True)
class MomentumParams:
    top_n: int = 10
    hold_rank: int = 20
    lookback: int = 252
    skip: int = 21


def parse_args():
    ap = argparse.ArgumentParser(description="Variant C: monthly cross-sectional momentum")
    ap.add_argument("--capital", type=float, default=settings.PAPER_INITIAL_CAPITAL)
    ap.add_argument("--max-dd", type=float, default=0.15, help="max drawdown limit, fraction")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--hold-rank", type=int, default=20)
    ap.add_argument("--lookback", type=int, default=252)
    ap.add_argument("--skip", type=int, default=21)
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--dp-charge", type=float, default=15.93)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--allow-dirty", action="store_true")
    return ap.parse_args()


def month_end_positions(index: pd.DatetimeIndex, first_pos: int) -> list[int]:
    pos = pd.Series(np.arange(len(index)), index=index)
    last = pos.groupby([index.year, index.month]).max()
    return [int(p) for p in last.to_numpy() if p >= first_pos]


def simulate(closes: pd.DataFrame, opens: pd.DataFrame, cm, mp: MomentumParams,
             cost: Params, mult: float = 1.0):
    """
    Returns (equity curve, invested fraction series, closed trades, traded notional,
    friction Rs (fees + slippage), number of rebalances).
    """
    dates = closes.index
    close_ff = closes.ffill()
    rebals = {p + 1: p for p in month_end_positions(dates, mp.lookback) if p + 1 < len(dates)}
    if not rebals:
        return pd.Series(dtype=float), pd.Series(dtype=float), pd.DataFrame(), 0.0, 0.0, 0

    cash = cost.capital
    holdings: dict[str, dict] = {}
    curve, invested, trades = {}, {}, []
    traded = friction = 0.0

    for i in range(min(rebals), len(dates)):
        d = dates[i]
        if i in rebals:
            sp = rebals[i]
            mom = closes.iloc[sp - mp.skip] / closes.iloc[sp - mp.lookback] - 1.0
            mom = mom[closes.iloc[sp].notna()].dropna().sort_values(ascending=False)
            rank = {t: r for r, t in enumerate(mom.index, 1)}
            prev_close = close_ff.iloc[i - 1]
            equity_prev = cash + sum(h["qty"] * prev_close[t] for t, h in holdings.items())
            day_open = opens.iloc[i]

            for t in [t for t in holdings if rank.get(t, 10 ** 9) > mp.hold_rank]:
                o = day_open[t]
                if pd.isna(o):
                    continue
                h = holdings.pop(t)
                xfill, xcost = exit_fill_cost(o, h["qty"], cm, cost, mult)
                cash += h["qty"] * xfill - xcost
                traded += h["qty"] * xfill
                friction += xcost + (o - xfill) * h["qty"]
                trades.append({"ticker": t, "entry_date": h["entry_date"], "exit_date": d,
                               "qty": h["qty"],
                               "net_pnl": (xfill - h["entry_fill"]) * h["qty"] - h["entry_cost"] - xcost})

            target = equity_prev / mp.top_n
            for t in mom.index[:mp.hold_rank]:
                if len(holdings) >= mp.top_n:
                    break
                o = day_open[t]
                if t in holdings or pd.isna(o):
                    continue
                fill_est = o * (1.0 + cost.slippage * mult)
                qty = min(int(target // fill_est), int(cash // (fill_est * (1.0 + cost.cash_buffer))))
                if qty < 1:
                    continue
                efill, ecost = entry_fill_cost(o, qty, cm, cost, mult)
                cash -= qty * efill + ecost
                traded += qty * efill
                friction += ecost + (efill - o) * qty
                holdings[t] = {"qty": qty, "entry_fill": efill, "entry_cost": ecost, "entry_date": d}

        held_value = sum(h["qty"] * close_ff.iloc[i][t] for t, h in holdings.items())
        curve[d] = cash + held_value
        invested[d] = held_value / (cash + held_value)

    return (pd.Series(curve, dtype=float), pd.Series(invested, dtype=float),
            pd.DataFrame(trades), traded, friction, len(rebals))


def count_variants(mp: MomentumParams) -> int:
    """Distinct variants ever run: A/B from the T2.1 log plus every distinct momentum param set."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "variant_log_momentum.csv"
    row = pd.DataFrame([{"timestamp": datetime.now().isoformat(timespec="seconds"),
                         "top_n": mp.top_n, "hold_rank": mp.hold_rank,
                         "lookback": mp.lookback, "skip": mp.skip}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    own = pd.read_csv(path).drop_duplicates(["top_n", "hold_rank", "lookback", "skip"])
    t21 = RESULTS_DIR / "variant_log.csv"
    existing = (len(pd.read_csv(t21).drop_duplicates(["variant", "stop_mult", "target_mult", "max_hold"]))
                if t21.exists() else 0)
    return existing + len(own)


def period_returns(curve: pd.Series, freq: str) -> pd.Series:
    return curve.resample(freq).last().pct_change().dropna()


def main():
    args = parse_args()
    mp = MomentumParams(args.top_n, args.hold_rank, args.lookback, args.skip)
    cost = Params(capital=args.capital, slippage=args.slippage_bps / 10_000.0,
                  dp_charge=args.dp_charge)

    frames = load_universe(NIFTY50_TICKERS, FEATURES_DIR)
    if not frames:
        logger.error("No feature files loaded. Run from the repo root.")
        sys.exit(1)
    warnings, extreme_days = data_quality_report(frames)
    dirty = extreme_days > 0

    closes = pd.concat({t: f.set_index("date")["close"] for t, f in frames.items()}, axis=1).sort_index()
    opens = pd.concat({t: f.set_index("date")["open"] for t, f in frames.items()}, axis=1).sort_index()
    bench = composite_index(frames)
    cm = IndiaCostModel()

    print(f"{SEP}\n  VARIANT C — monthly 12-1 momentum | top {mp.top_n}, hold while rank <= {mp.hold_rank} | "
          f"capital Rs {args.capital:,.0f}\n{SEP}")
    print("  Biases: survivorship (today's large caps), benchmark is frictionless and daily-rebalanced,")
    print("  entry at next open, DP charge/slippage PROPOSED. Params are literature defaults, not tuned.")
    if warnings:
        print("DATA QUALITY WARNINGS:")
        for w in warnings:
            print("  -", w)

    curve, invested, trades, traded, friction, n_reb = simulate(closes, opens, cm, mp, cost)
    if curve.empty:
        print("  Not enough history for the lookback window.")
        return
    stress_curve = simulate(closes, opens, cm, mp, cost, STRESS_MULT)[0]

    n_variants = count_variants(mp)
    alpha = 0.05 / n_variants
    bench_w = bench[(bench.index >= curve.index[0]) & (bench.index <= curve.index[-1])]
    bench_curve = bench_w / bench_w.iloc[0] * args.capital
    em, bm = equity_metrics(curve, args.capital, traded), equity_metrics(bench_curve, args.capital, 0.0)

    m_ret, b_ret = period_returns(curve, "ME"), period_returns(bench_curve, "ME")
    active = (m_ret - b_ret).dropna()
    lo, hi = bootstrap_mean_ci(active.to_numpy(), alpha, args.n_boot)
    s_active = (period_returns(stress_curve, "ME") - b_ret).dropna()

    years = (curve.index[-1] - curve.index[0]).days / 365.25
    print(f"\n── RESULT ({curve.index[0].date()} -> {curve.index[-1].date()}, {n_reb} rebalances) ──")
    print(f"  {'':<18}{'Strategy':>12}{'Benchmark':>12}")
    print(f"  {'Total return':<18}{em['total_return'] * 100:>11.1f}%{bm['total_return'] * 100:>11.1f}%")
    print(f"  {'CAGR':<18}{em['cagr'] * 100:>11.1f}%{bm['cagr'] * 100:>11.1f}%")
    print(f"  {'Max drawdown':<18}{em['max_dd'] * 100:>11.1f}%{bm['max_dd'] * 100:>11.1f}%")
    print(f"  {'Sharpe (rf=0)':<18}{em['sharpe']:>12.2f}{bm['sharpe']:>12.2f}")
    print(f"  {'Calmar':<18}{em['calmar']:>12.2f}{bm['calmar']:>12.2f}")
    print(f"  Benchmark = equal-weight universe buy&hold: survivorship-flattered and frictionless.")

    print(f"\n── ACTIVE RETURN vs BENCHMARK (monthly, n={len(active)}) ──")
    print(f"  Mean {active.mean() * 100:+.3f}%/month | {(1 - alpha) * 100:.1f}% CI "
          f"[{lo * 100:+.3f}%, {hi * 100:+.3f}%] (adjusted for {n_variants} variant(s) ever run)")

    yearly = pd.DataFrame({"strategy": period_returns(curve, "YE") * 100,
                           "benchmark": period_returns(bench_curve, "YE") * 100}).round(1)
    print("\n── CALENDAR YEARS (first/last may be partial) ──")
    print(yearly.to_string())

    edges = [curve.index[0]]
    while edges[-1] <= curve.index[-1]:
        edges.append(edges[-1] + pd.DateOffset(months=FOLD_MONTHS))
    fold_active = []
    for s, e in zip(edges[:-1], edges[1:]):
        cs, bs = curve[(curve.index >= s) & (curve.index < e)], bench_curve[(bench_curve.index >= s) & (bench_curve.index < e)]
        if len(cs) > 20:
            fold_active.append(cs.iloc[-1] / cs.iloc[0] - bs.iloc[-1] / bs.iloc[0])
    pos_share = np.mean([a > 0 for a in fold_active]) if fold_active else float("nan")

    friction_pct = friction / curve.mean() / years * 100
    print("\n── TRADING ──")
    print(f"  Closed trades {len(trades)} | turnover {em['turnover']:.1f}x/yr | "
          f"avg invested {invested.mean() * 100:.0f}% of equity (idle cash earns 0)")
    print(f"  Friction (fees + slippage) Rs {friction:,.0f} total = {friction_pct:.2f}% of equity per year")
    print(f"  Cost stress (+25%): final equity Rs {stress_curve.iloc[-1]:,.0f} vs Rs {curve.iloc[-1]:,.0f}; "
          f"mean active {s_active.mean() * 100:+.3f}%/month")

    checks = [
        (f"M0 >= {MIN_REBALANCES} rebalances", n_reb >= MIN_REBALANCES, f"{n_reb}"),
        ("M1 net CAGR > benchmark CAGR", em["cagr"] > bm["cagr"],
         f"{em['cagr'] * 100:.1f}% vs {bm['cagr'] * 100:.1f}%"),
        ("M2 active-return CI lower bound > 0", lo > 0, f"{lo * 100:+.3f}%/month"),
        (f"M3 >= {MIN_ACTIVE_FOLDS_POSITIVE * 100:.0f}% of 6-month folds beat benchmark",
         pos_share >= MIN_ACTIVE_FOLDS_POSITIVE,
         f"{int(round(pos_share * len(fold_active)))}/{len(fold_active)} folds" if fold_active else "n/a"),
        (f"M4 max drawdown <= {args.max_dd * 100:.0f}%", abs(em["max_dd"]) <= args.max_dd,
         f"{em['max_dd'] * 100:.1f}%"),
        (f"M5 Calmar >= {MIN_CALMAR:.1f}", em["calmar"] >= MIN_CALMAR, f"{em['calmar']:.2f}"),
        ("M6 survives +25% costs (active >= 0)", s_active.mean() >= 0, f"{s_active.mean() * 100:+.3f}%/month"),
    ]
    print("\n── CRITERIA ──")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<52} {detail}")
    if dirty and not args.allow_dirty:
        verdict = "INVALID (unadjusted corporate actions in the data)"
    else:
        verdict = "PASS" if all(ok for _, ok, _ in checks) else "FAIL"
        verdict += "  (UNRELIABLE: dirty data)" if dirty else ""
    print(f"\n  VERDICT: {verdict}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    curve.rename("equity").to_csv(RESULTS_DIR / "t21_C_equity.csv")
    trades.to_csv(RESULTS_DIR / "t21_C_trades.csv", index=False)
    print(SEP)


if __name__ == "__main__":
    main()
