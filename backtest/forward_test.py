"""
backtest/forward_test.py — Does the LLM layer add value? Forward test from the live database.

No change to jobs.py is needed: the paper-trading database already records every signal
(signals table), every thesis (trade_theses) and every no-trade decision (no_trade_log), each
with a timestamp written BEFORE the outcome exists. This script reads them read-only, joins
realised prices from the (append-updated) warehouse, and answers one question:

    Are tickers the LLM layer SELECTED (generated a thesis for) better than tickers the system
    evaluated but did not select?

Selection = a thesis was generated, whether or not the risk gate then approved it: the risk
gate's mechanics (reward-to-risk floors, cash, sector caps) are independent of the LLM's judgment
and would otherwise starve the test of samples. Evaluations where the system failed to evaluate
(JSON parse failure, null reason, signals with no recorded decision) are DATA_FAILURE / NO_DECISION and
are excluded from the comparison and reported separately. TRADED is shown as a sub-group.

Unit of analysis: one (ticker, trading day) evaluation. Outcome: excess return = the ticker's
return from the NEXT open to the close h trading days after the evaluation day (h = 5, 10, 20),
minus the equal-weight average of the whole warehouse universe over the same window. That
removes market direction, so what is left is selection. Short theses are sign-flipped.

Statistics: date-clustered bootstrap (evaluations on the same day share market conditions), CI
level Bonferroni-adjusted over the three horizons. A verdict is only given when each group has
at least --min-n evaluations with a completed window; below that the output says INSUFFICIENT.

Also reports per-agent signal quality (technical / fundamental / macro) as the correlation of
signed confidence with excess return, and writes a hashed snapshot of the evaluation table so a
result can be shown to be unedited.

Run from the repo root, after updating the warehouse (python data/bhavcopy_append.py):
    python -m backtest.forward_test
"""
import argparse
import hashlib
import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.engine import load_universe
from backtest.signal_ic import forward_return
from data.signal_replay import NIFTY50_TICKERS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("forward_test")

FEATURES_DIR = Path("data/features")
RESULTS_DIR = Path("backtest/results")
DEFAULT_DB = Path("storage/trading_agent.db")
SEP = "=" * 78
HORIZONS = (5, 10, 20)
BIAS_SIGN = {"bullish": 1.0, "bearish": -1.0, "neutral": 0.0}
GATE_PREFIXES = (("RISK_BLOCKED", "GATE_RISK"), ("INSUFFICIENT_ALIGNED", "GATE_ALIGN"),
                 ("SHORT_SUPPRESSED", "GATE_SHORT"))
_SEED = 20261009


def parse_args():
    ap = argparse.ArgumentParser(description="Forward test: LLM-traded vs evaluated-but-not-traded")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--min-n", type=int, default=30,
                    help="minimum evaluations per group (with completed windows) before a verdict")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--since", type=pd.Timestamp, default=None,
                    help="only evaluate decisions on/after this date: use the forward-test-start tag date,\n"
                         "so decisions made by an earlier system version never enter the test")
    return ap.parse_args()


# ── Loading ───────────────────────────────────────────────────────────────────

def _to_date(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, errors="coerce", format="mixed")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return t.dt.normalize()


def _clean_ticker(s: pd.Series) -> pd.Series:
    return s.str.upper().str.replace(r"\.(NS|BO)$", "", regex=True)


def load_db(db: Path):
    if not db.exists():
        logger.error("Database not found at %s (use --db).", db)
        sys.exit(1)
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)   # read-only: never blocks the app
    try:
        sig_table = None
        for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            cols = {r[1] for r in con.execute(f"PRAGMA table_info('{name}')").fetchall()}
            if {"agent_type", "direction_bias", "confidence", "ticker"} <= cols:
                sig_table = name
        if sig_table is None:
            logger.error("No signals table found (needs agent_type, direction_bias, confidence).")
            sys.exit(1)
        signals = pd.read_sql(f"SELECT ticker, agent_type, direction_bias, confidence, generated_at "
                              f"FROM {sig_table}", con)
        theses = pd.read_sql("SELECT ticker, direction, conviction, status, created_at "
                             "FROM trade_theses", con)
        no_trade = pd.read_sql("SELECT ticker, created_at, no_trade_reason FROM no_trade_log", con)
    finally:
        con.close()
    for df, col in ((signals, "generated_at"), (theses, "created_at"), (no_trade, "created_at")):
        df["ticker"] = _clean_ticker(df["ticker"])
        df["date"] = _to_date(df[col])
    return signals.dropna(subset=["date"]), theses.dropna(subset=["date"]), no_trade.dropna(subset=["date"])


# ── Evaluation table ──────────────────────────────────────────────────────────

def build_evaluations(signals, theses, no_trade) -> pd.DataFrame:
    """One row per (ticker, date) with agent scores and the system's decision."""
    last = signals.sort_values("generated_at").groupby(["ticker", "date", "agent_type"]).tail(1)
    bias = last.pivot(index=["ticker", "date"], columns="agent_type", values="direction_bias")
    conf = last.pivot(index=["ticker", "date"], columns="agent_type", values="confidence")
    scores = bias.apply(lambda c: c.map(BIAS_SIGN)) * conf
    scores.columns = [f"score_{c}" for c in scores.columns]

    approved = theses[theses["status"] == "approved"].sort_values("created_at") \
        .groupby(["ticker", "date"]).tail(1).set_index(["ticker", "date"])
    thesis_days = set(zip(theses["ticker"], theses["date"]))
    no_trade = no_trade.assign(category="ORCH_NO_TRADE")
    for prefix, label in GATE_PREFIXES:
        no_trade.loc[no_trade["no_trade_reason"].fillna("").str.startswith(prefix), "category"] = label
    reason = no_trade["no_trade_reason"].fillna("").str.strip()
    no_trade.loc[(reason == "") | reason.str.startswith("json_parse_failure"), "category"] = "DATA_FAILURE"
    nt_cat = no_trade.groupby(["ticker", "date"])["category"].first()

    keys = scores.index.union(approved.index).union(nt_cat.index).union(pd.MultiIndex.from_tuples(
        sorted(thesis_days), names=["ticker", "date"]))
    ev = pd.DataFrame(index=keys).join(scores)
    ev["decision"] = "NO_DECISION"
    ev.loc[ev.index.isin(nt_cat.index), "decision"] = ev.index[ev.index.isin(nt_cat.index)].map(nt_cat)
    ev.loc[ev.index.isin(list(thesis_days)), "decision"] = "THESIS_BLOCKED"
    ev.loc[ev.index.isin(approved.index), "decision"] = "TRADED"
    ev["sign"] = 1.0
    short = approved["direction"] == "short"
    ev.loc[short[short].index, "sign"] = -1.0
    ev["traded"] = ev["decision"] == "TRADED"
    ev["selected"] = ev["decision"].isin(["TRADED", "THESIS_BLOCKED"])
    ev["usable"] = ~ev["decision"].isin(["DATA_FAILURE", "NO_DECISION"])
    return ev.reset_index()


def attach_outcomes(ev: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    indexed = {t: f.set_index("date") for t, f in frames.items()}
    for h in HORIZONS:
        wide = pd.concat({t: forward_return(f, h) for t, f in indexed.items()}, axis=1).sort_index()
        excess = wide.sub(wide.mean(axis=1), axis=0).stack()
        key = pd.MultiIndex.from_frame(ev[["date", "ticker"]])
        ev[f"x{h}"] = excess.reindex(key).to_numpy() * ev["sign"].to_numpy()
    return ev


# ── Statistics ────────────────────────────────────────────────────────────────

def _date_arrays(df: pd.DataFrame, col: str, mask: pd.Series, dates: np.ndarray):
    sub = df[mask & df[col].notna()]
    g = sub.groupby("date")[col].agg(["sum", "count"]).reindex(dates).fillna(0.0)
    return g["sum"].to_numpy(), g["count"].to_numpy()


def cluster_ci(df: pd.DataFrame, col: str, mask_a: pd.Series, mask_b: pd.Series | None,
               alpha: float, n_boot: int):
    """Date-clustered bootstrap CI of mean(col | A), or of mean(A) - mean(B) when mask_b is given."""
    dates = np.sort(df["date"].unique())
    sa, na = _date_arrays(df, col, mask_a, dates)
    rng = np.random.default_rng(_SEED)
    pick = rng.integers(0, len(dates), size=(n_boot, len(dates)))
    with np.errstate(invalid="ignore", divide="ignore"):
        stat = sa[pick].sum(axis=1) / na[pick].sum(axis=1)
        if mask_b is not None:
            sb, nb = _date_arrays(df, col, mask_b, dates)
            stat = stat - sb[pick].sum(axis=1) / nb[pick].sum(axis=1)
    stat = stat[np.isfinite(stat)]
    if len(stat) < 100:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(stat, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    return float(stat.mean()), float(lo), float(hi)


def rank_ic_ci(df: pd.DataFrame, score: str, col: str, alpha: float, n_boot: int):
    sub = df[[score, col, "date"]].dropna()
    if len(sub) < 30:
        return float("nan"), float("nan"), float("nan"), len(sub)
    rx, ry = sub[score].rank().to_numpy(), sub[col].rank().to_numpy()
    sub = sub.assign(x=rx, y=ry, xx=rx * rx, yy=ry * ry, xy=rx * ry, n=1.0)
    g = sub.groupby("date")[["x", "y", "xx", "yy", "xy", "n"]].sum().to_numpy()
    rng = np.random.default_rng(_SEED + 1)
    pick = rng.integers(0, len(g), size=(min(n_boot, 5000), len(g)))
    s = g[pick].sum(axis=1)
    n_, sx, sy, sxx, syy, sxy = s[:, 5], s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n_ * sxy - sx * sy) / np.sqrt((n_ * sxx - sx ** 2) * (n_ * syy - sy ** 2))
    r = r[np.isfinite(r)]
    point = float(np.corrcoef(rx, ry)[0, 1])
    lo, hi = np.percentile(r, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    return point, float(lo), float(hi), len(sub)


# ── Report ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    signals, theses, no_trade = load_db(args.db)
    if args.since is not None:
        signals, theses, no_trade = (d[d["date"] >= args.since] for d in (signals, theses, no_trade))
    frames = load_universe(NIFTY50_TICKERS, FEATURES_DIR)
    if not frames:
        logger.error("No feature files loaded. Run from the repo root.")
        sys.exit(1)
    ev = attach_outcomes(build_evaluations(signals, theses, no_trade), frames)
    ev = ev[ev["ticker"].isin(frames)]
    alpha = 0.05 / len(HORIZONS)
    conf = (1 - alpha) * 100
    last_wh = max(f["date"].max() for f in frames.values())

    print(f"{SEP}\n  FORWARD TEST — LLM-traded vs evaluated-but-not-traded\n{SEP}")
    print(f"  Evaluations: {len(ev)} ticker-days, {ev['date'].min().date()} -> {ev['date'].max().date()} "
          f"| warehouse updated through {last_wh.date()}")
    print("  Decisions:", ", ".join(f"{k}={v}" for k, v in ev["decision"].value_counts().items()))
    if len(ev) == 0:
        print("  Nothing to evaluate yet.")
        return

    print(f"  Usable for comparison: {int(ev['usable'].sum())} (selected {int((ev['selected'] & ev['usable']).sum())}, "
          f"not selected {int((~ev['selected'] & ev['usable']).sum())}); "
          f"excluded as data failures / no decision: {int((~ev['usable']).sum())}")
    print(f"\n── MEAN EXCESS RETURN vs universe, % (date-clustered {conf:.1f}% CI) ──")
    verdict_lines = []
    for h in HORIZONS:
        col = f"x{h}"
        traded, rest = ev["selected"] & ev["usable"], ~ev["selected"] & ev["usable"]
        n_t, n_r = int((traded & ev[col].notna()).sum()), int((rest & ev[col].notna()).sum())
        print(f"\n  Horizon {h} trading days — complete windows: selected n={n_t}, not-selected n={n_r}")
        rows = []
        for label, mask in (("SELECTED (thesis generated)", traded), ("NOT SELECTED (usable)", rest)):
            m, lo, hi = cluster_ci(ev, col, mask, None, alpha, args.n_boot)
            rows.append({"group": label, "n": int((mask & ev[col].notna()).sum()),
                         "mean%": m * 100, "ci_lo%": lo * 100, "ci_hi%": hi * 100,
                         "hit%": float((ev.loc[mask, col].dropna() > 0).mean() * 100)})
        for label in sorted(set(ev["decision"])):
            mask = ev["decision"] == label
            sub = ev.loc[mask, col].dropna()
            rows.append({"group": f"  - {label}", "n": len(sub), "mean%": sub.mean() * 100 if len(sub) else np.nan,
                         "ci_lo%": np.nan, "ci_hi%": np.nan, "hit%": (sub > 0).mean() * 100 if len(sub) else np.nan})
        print(pd.DataFrame(rows).round(3).to_string(index=False))

        d, lo, hi = cluster_ci(ev, col, traded, rest, alpha, args.n_boot)
        se_note = f"{d * 100:+.3f}% [{lo * 100:+.3f}%, {hi * 100:+.3f}%]" if np.isfinite(d) else "n/a"
        if min(n_t, n_r) < args.min_n:
            verdict = f"INSUFFICIENT (need >= {args.min_n} per group; selected n={n_t})"
        elif lo > 0:
            verdict = "SELECTED BEAT NOT-SELECTED (CI above zero)"
        elif hi < 0:
            verdict = "SELECTED WORSE THAN NOT-SELECTED (CI below zero)"
        else:
            verdict = "NOT DISTINGUISHABLE FROM ZERO"
        print(f"  Selected minus not-selected: {se_note}  ->  {verdict}")
        verdict_lines.append(f"h={h}: {verdict}")

    print(f"\n── PER-AGENT SIGNAL QUALITY: rank correlation of signed confidence with excess return ──")
    rows = []
    usable = ev[ev["usable"]]
    for score in [c for c in ev.columns if c.startswith("score_")]:
        for h in HORIZONS:
            r, lo, hi, n = rank_ic_ci(usable, score, f"x{h}", alpha, args.n_boot)
            rows.append({"agent": score[6:], "h": h, "n": n, "corr": r, f"ci_lo": lo, "ci_hi": hi,
                         "verdict": "n/a" if not np.isfinite(r) else
                         ("positive" if lo > 0 else "negative" if hi < 0 else "indistinguishable from 0")})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    snap = RESULTS_DIR / f"forward_eval_{pd.Timestamp.now():%Y%m%d}.csv"
    ev.sort_values(["date", "ticker"]).to_csv(snap, index=False)
    digest = hashlib.sha256(snap.read_bytes()).hexdigest()
    print(f"\n  Snapshot: {snap}\n  SHA-256: {digest}\n  (commit the snapshot and hash to show results were not edited)")
    print(f"  Verdicts: {' | '.join(verdict_lines)}\n{SEP}")


if __name__ == "__main__":
    main()