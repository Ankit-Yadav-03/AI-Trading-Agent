"""
backtest/engine.py — Data loading, trade simulation and portfolio simulation for T2.1.

Design (all frozen by the T2.1 spec):
  - Signal at close of day t -> entry at OPEN of day t+1.
  - Stop = entry - stop_mult*ATR, target = entry + target_mult*ATR (ATR at day t),
    fixed at entry (no trailing). Time stop = close of bar entry+max_hold.
  - Intrabar ambiguity: if one bar touches both stop and target, stop is assumed first.
  - Gap through stop fills at the open, not the stop price. Favourable gap through
    target also fills at the open.
  - One open trade per ticker (a new signal while a trade is open is ignored), so
    trades are not overlapping copies of each other.
  - Trades that never exit before the data ends are dropped (censored), and counted.
  - Costs: IndiaCostModel transaction costs + DP charge per sell + slippage on both
    fills. Capital-gains tax is deliberately excluded: it is not a property of the
    signal, and the model taxes gains without offsetting losses.
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REGIME_WARMUP_BARS = 60


@dataclass(frozen=True)
class Params:
    capital: float
    stop_mult: float = 2.0
    target_mult: float = 3.6          # 1.8 x the 2.0 ATR stop distance (spec)
    max_hold: int = 20
    risk_pct: float = 0.01            # rules.py: flat 1% until 20 trades logged
    max_pos_pct: float = 0.20         # rules.py: MAX_RISK_PER_TRADE_PCT * 10
    max_positions: int = 10
    max_per_sector: int = 2
    max_sector_conc: float = 0.30
    cash_buffer: float = 0.10         # rules.py CASH_BUFFER_PCT
    slippage: float = 0.0005          # per side, fraction of price
    dp_charge: float = 15.93          # per sell; 13.5 + 18% GST. VERIFY with broker schedule


# ── Data loading ──────────────────────────────────────────────────────────────

def load_universe(tickers: list[str], features_dir: Path) -> dict[str, pd.DataFrame]:
    """Return {ticker: full frame sorted by date} (warm-up rows still included)."""
    frames = {}
    for t in tickers:
        path = features_dir / f"{t}.parquet"
        if not path.exists():
            logger.warning("%s: feature file not found, skipped", t)
            continue
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        frames[t] = df.sort_values("date").reset_index(drop=True)
    return frames


# Large single-day moves verified as REAL price action, not unadjusted corporate actions.
ACKNOWLEDGED_REAL_MOVES = {("INDUSINDBK", "2025-03-11")}


def data_quality_report(frames: dict[str, pd.DataFrame]) -> tuple[list[str], int]:
    """
    Cheap sanity checks. Returns (warning strings, count of unacknowledged extreme days).
    A |1d return| > 25% is almost always an unadjusted split/bonus/demerger.
    """
    warnings, extreme_total = [], 0
    for t, df in frames.items():
        dup = int(df["date"].duplicated().sum())
        if dup:
            warnings.append(f"{t}: {dup} duplicate dates")
        extreme = df.loc[df["return_1d"].abs() > 0.25, "date"]
        extreme = extreme[[(t, d.strftime("%Y-%m-%d")) not in ACKNOWLEDGED_REAL_MOVES
                           for d in extreme]]
        if len(extreme):
            extreme_total += len(extreme)
            days = ", ".join(d.strftime("%Y-%m-%d") for d in extreme.head(3))
            warnings.append(
                f"{t}: {len(extreme)} day(s) with |1d return| > 25% (e.g. {days}) "
                "— likely unadjusted corporate action"
            )
        gaps = df["date"].diff().dt.days
        if (gaps > 10).any():
            warnings.append(f"{t}: {int((gaps > 10).sum())} gap(s) > 10 calendar days")
    return warnings, extreme_total


def composite_index(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """Equal-weight, daily-rebalanced composite of the universe (NIFTY proxy and benchmark)."""
    rets = pd.concat(
        {t: f.set_index("date")["return_1d"] for t, f in frames.items()}, axis=1
    ).sort_index().mean(axis=1)
    return (1.0 + rets.fillna(0.0)).cumprod()


def composite_regime(idx: pd.Series) -> pd.Series:
    """
    Point-in-time trend regime from the composite index. PROXY for NIFTY: the warehouse
    holds no index series. Same rules and thresholds as classify_market_regime() in
    jobs.py (EMA20 5-day slope, 5d return, price vs EMA50). Every input is causal.
    """
    ema20 = idx.ewm(span=20, adjust=False).mean()
    ema50 = idx.ewm(span=50, adjust=False).mean()
    slope = (ema20 - ema20.shift(5)) / ema20.shift(5) * 100
    ret_5d = idx.pct_change(5) * 100
    above50 = idx > ema50

    regime = pd.Series("sideways", index=idx.index)
    regime[(slope > 0.15) & (ret_5d > 0) & above50] = "bull_trend"
    regime[(slope < -0.15) & (ret_5d < 0) & ~above50] = "bear_trend"
    regime.iloc[:REGIME_WARMUP_BARS] = "unknown"
    return regime


# ── Sizing and costs ──────────────────────────────────────────────────────────

def position_qty(entry: float, risk_per_share: float, equity: float, p: Params) -> int:
    """
    Mirrors risk/rules.py: size to risk_pct of equity, cap position value at
    max_pos_pct, and never size below ONE share — even when one share risks more
    than the intended amount. Cash availability is checked separately.
    """
    by_risk = int(p.risk_pct * equity // risk_per_share)
    by_cap = int(p.max_pos_pct * equity // entry)
    return max(1, min(by_risk, by_cap))


def entry_fill_cost(entry_raw: float, qty: int, cm, p: Params, mult: float = 1.0):
    fill = entry_raw * (1.0 + p.slippage * mult)
    cost = cm.calculate_transaction_cost(fill, qty, "buy") * mult
    return fill, cost


def exit_fill_cost(exit_raw: float, qty: int, cm, p: Params, mult: float = 1.0):
    fill = exit_raw * (1.0 - p.slippage * mult)
    cost = (cm.calculate_transaction_cost(fill, qty, "sell") + p.dp_charge) * mult
    return fill, cost


# ── Trade simulation ──────────────────────────────────────────────────────────

def simulate_ticker(df: pd.DataFrame, signal: pd.Series, ticker: str, p: Params):
    """
    Simulate every signal on one ticker. Returns (list of raw trade dicts, n_censored).
    df must be sorted by date with a clean 0..n-1 index, same index as signal.
    """
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = df["atr_14"].to_numpy(float)
    dates = df["date"].to_numpy()
    n = len(df)
    trades, censored, busy_until = [], 0, -1

    for i in np.flatnonzero(signal.to_numpy()):
        e = i + 1
        if e >= n or e <= busy_until or not atr[i] > 0:
            continue
        entry = o[e]
        risk = p.stop_mult * atr[i]
        stop, target = entry - risk, entry + p.target_mult * atr[i]
        last = e + p.max_hold

        exit_idx = exit_px = reason = None
        for j in range(e, min(last, n - 1) + 1):
            if j > e:
                if o[j] <= stop:
                    exit_idx, exit_px, reason = j, o[j], "stop_gap"
                    break
                if o[j] >= target:
                    exit_idx, exit_px, reason = j, o[j], "target_gap"
                    break
            if l[j] <= stop:
                exit_idx, exit_px, reason = j, stop, "stop"
                break
            if h[j] >= target:
                exit_idx, exit_px, reason = j, target, "target"
                break
            if j == last:
                exit_idx, exit_px, reason = j, c[j], "time"
                break

        if exit_idx is None:
            censored += 1
            continue

        busy_until = exit_idx
        trades.append({
            "ticker": ticker,
            "signal_date": pd.Timestamp(dates[i]),
            "entry_date": pd.Timestamp(dates[e]),
            "exit_date": pd.Timestamp(dates[exit_idx]),
            "entry_raw": float(entry),
            "exit_raw": float(exit_px),
            "risk_per_share": float(risk),
            "reason": reason,
            "hold_days": int(exit_idx - e),
        })
    return trades, censored


def price_signal_level(raw: pd.DataFrame, cm, p: Params, mult: float = 1.0) -> pd.DataFrame:
    """
    Signal-level pricing: every trade sized as if it had the full starting capital to
    itself (no concurrency or cash limits). Isolates signal quality from portfolio
    mechanics. risk_pct_actual shows how far the live one-share minimum pushes real
    risk above the intended risk_pct on expensive tickers.
    """
    rows = []
    for t in raw.itertuples(index=False):
        qty = position_qty(t.entry_raw, t.risk_per_share, p.capital, p)
        efill, ecost = entry_fill_cost(t.entry_raw, qty, cm, p, mult)
        xfill, xcost = exit_fill_cost(t.exit_raw, qty, cm, p, mult)
        net = (xfill - efill) * qty - ecost - xcost
        gross = (t.exit_raw - t.entry_raw) * qty
        rows.append({
            **t._asdict(),
            "qty": qty,
            "gross_pnl": gross,
            "net_pnl": net,
            "friction": gross - net,
            "dp_share": p.dp_charge * mult,
            "risk_pct_actual": qty * t.risk_per_share / p.capital,
            "r_net": net / (qty * t.risk_per_share),
        })
    return pd.DataFrame(rows)


# ── Portfolio simulation ──────────────────────────────────────────────────────

def run_portfolio(raw: pd.DataFrame, closes: dict[str, pd.Series],
                  sector_map: dict[str, str], cm, p: Params, mult: float = 1.0):
    """
    Capital-constrained simulation over the same raw trades.
    Per day: entries at the open (cash/equity as of the prior close), then exits,
    then mark-to-market at the close. Candidates are ranked alphabetically by ticker
    on purpose — a deterministic key that smuggles in no selection skill.
    Returns (closed trades DataFrame, daily equity Series, traded notional).
    """
    by_entry = {d: g.sort_values("ticker").to_dict("records")
                for d, g in raw.groupby("entry_date")}
    start = raw["entry_date"].min()
    dates = sorted(d for d in set().union(*(set(s.index) for s in closes.values()))
                   if d >= start)

    cash = equity = p.capital
    open_, closed, curve, traded = [], [], {}, 0.0

    for d in dates:
        for t in by_entry.get(d, []):
            sector = sector_map.get(t["ticker"], t["ticker"])
            if len(open_) >= p.max_positions:
                continue
            if sum(1 for o in open_ if o["sector"] == sector) >= p.max_per_sector:
                continue
            qty = position_qty(t["entry_raw"], t["risk_per_share"], equity, p)
            fill_est = t["entry_raw"] * (1.0 + p.slippage * mult)
            qty = min(qty, int(cash // (fill_est * (1.0 + p.cash_buffer))))
            if qty < 1:
                continue
            sector_value = sum(o["qty"] * o["entry_raw"] for o in open_
                               if o["sector"] == sector) + qty * t["entry_raw"]
            if sector_value > p.max_sector_conc * equity:
                continue
            efill, ecost = entry_fill_cost(t["entry_raw"], qty, cm, p, mult)
            cash -= qty * efill + ecost
            traded += qty * efill
            open_.append({**t, "qty": qty, "sector": sector, "entry_fill": efill,
                          "entry_cost": ecost})

        still = []
        for o in open_:
            if o["exit_date"] != d:
                still.append(o)
                continue
            xfill, xcost = exit_fill_cost(o["exit_raw"], o["qty"], cm, p, mult)
            cash += o["qty"] * xfill - xcost
            traded += o["qty"] * xfill
            net = (xfill - o["entry_fill"]) * o["qty"] - o["entry_cost"] - xcost
            closed.append({
                "ticker": o["ticker"], "entry_date": o["entry_date"],
                "exit_date": d, "qty": o["qty"], "reason": o["reason"],
                "net_pnl": net,
                "r_net": net / (o["qty"] * o["risk_per_share"]),
            })
        open_ = still

        equity = cash + sum(o["qty"] * closes[o["ticker"]].asof(d) for o in open_)
        curve[d] = equity

    return pd.DataFrame(closed), pd.Series(curve, dtype=float), traded