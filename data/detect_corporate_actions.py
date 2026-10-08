"""
data/detect_corporate_actions.py — Find unadjusted splits/bonuses/demergers in raw bhavcopy.

The stored bhavcopy has no previous-close column, so the exchange's own adjustment
factor is unavailable. This detector infers events from two facts:
  1. Price jumps overnight by a clean ratio (1:1 bonus -> 0.5, 1:10 split -> 0.1, ...)
  2. Traded VALUE (turnover, INR) is continuous across a split while share volume
     scales by the inverse ratio. A genuine crash/spike shows a turnover surge instead.

A candidate must pass ALL four "is this a corporate action?" tests, otherwise it is
classed REAL MOVE and never proposed:
  1. turnover continuous: median turnover after ~= before (|ln ratio| <= 0.5); skipped when
     the overnight move exceeds 65% (e.g. 1:5 and 1:10 splits, where post-split volume surges)
  2. no turnover spike on the day itself (<= 2.5x the pre-event median) — news crashes spike
  3. normal intraday range on the day (<= max(3x pre-event median range, 4%)) — crashes are wide
  4. the open already gapped to the new level (|ln(open gap / close ratio)| <= 0.06)
Tests 2-4 exist because tests on turnover alone mislabelled 2024-06-04 (election-day crash),
the 2022 windfall-tax drop and similar as 5/6 "bonus" events.

Confidence for candidates that pass all four tests:
  HIGH    price and inverse volume ratio snap to the SAME clean ratio AND the factor is <= 0.6
          (or >= 1/0.6). Only these are auto-accepted.
  MEDIUM  a clean ratio is matched by price and/or volume but the evidence is incomplete, or the
          ratio is mild (0.6-1.0: 1:3, 1:4, 1:5 bonus) — mild ratios overlap ordinary large
          moves, so a human must confirm them against the NSE corporate-actions page
  MANUAL  passes all four tests but the ratio is not clean (typical of a demerger) — replace
          the factor with the exchange ratio before using it

Usage (repo root):
    python data/detect_corporate_actions.py                  # scan Nifty-50 list, write proposals
    python data/detect_corporate_actions.py --accept-high    # also merge HIGH rows into
                                                             # config/corporate_actions.csv
    python data/detect_corporate_actions.py --tickers WIPRO NESTLEIND
    python data/detect_corporate_actions.py --inspect KOTAKBANK 2026-01-14   # raw rows + verdict

Review the printed table. MEDIUM/MANUAL rows are never auto-accepted.
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from bhavcopy_loader import NIFTY50_TICKERS, load_bhavcopy
from corporate_actions import ACTIONS_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

PROPOSED_PATH = Path("config/corporate_actions_proposed.csv")

MIN_MOVE = 0.12            # candidate when |overnight price change| >= 12%
WINDOW = 20                # trading days either side used for median comparisons
MIN_WINDOW = 8             # minimum rows required on each side
TURNOVER_TOL = 0.5         # continuity: |ln(turnover_post / turnover_pre)| <= 0.5
EXTREME_RATIO = 0.35       # a >65% overnight move skips the continuity test: splits of this size
                           # attract retail volume, and no Nifty large-cap genuinely moves this much
MAX_TURNOVER_SPIKE = 2.5   # day-of turnover vs pre-event median
MAX_RANGE_MULT = 3.0       # day-of range vs pre-event median range
MIN_RANGE_CAP = 0.04       # ...but ranges up to 4% are always allowed
GAP_TOL = 0.06             # |ln((open / prev close) / (close / prev close))|
PRICE_SNAP_TOL = 0.08      # |ln(price ratio / clean)| <= 0.08 counts as the clean ratio
VOLUME_SNAP_TOL = 0.15     # volume medians are noisier than price, so a wider band
AUTO_ACCEPT_MAX_FACTOR = 0.6   # milder adjustments overlap ordinary large moves

CLEAN_RATIOS = [1 / 20, 1 / 10, 1 / 5, 1 / 4, 1 / 3, 2 / 5, 1 / 2, 3 / 5, 2 / 3,
                3 / 4, 4 / 5, 5 / 6, 2.0, 5.0, 10.0]   # includes reverse splits


def snap(x: float, tol: float) -> float | None:
    if not np.isfinite(x) or x <= 0:
        return None
    best = min(CLEAN_RATIOS, key=lambda c: abs(np.log(x / c)))
    return best if abs(np.log(x / best)) <= tol else None


def detect_symbol(df: pd.DataFrame) -> list[dict]:
    """df: one symbol, date-sorted, with date/close/volume/turnover."""
    open_ = df["open"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    volume = df["volume"].to_numpy(float)
    turnover = df["turnover"].to_numpy(float)
    dates = df["date"].to_numpy()
    if len(df) < 2 * MIN_WINDOW:
        return []

    day_range = (high - low) / close
    ratio = close[1:] / close[:-1]
    candidates = np.flatnonzero(np.abs(np.log(ratio)) >= np.log(1 + MIN_MOVE)) + 1
    events = []
    for t in candidates:
        pre, post = slice(max(0, t - WINDOW), t), slice(t + 1, t + 1 + WINDOW)
        if (t - pre.start) < MIN_WINDOW or len(close[post]) < MIN_WINDOW:
            continue
        r = close[t] / close[t - 1]
        tr = np.median(turnover[post]) / np.median(turnover[pre])
        vr = np.median(volume[post]) / np.median(volume[pre])
        base = {"ex_date": pd.Timestamp(dates[t]), "price_ratio": round(r, 4),
                "turnover_ratio": round(tr, 2), "volume_ratio": round(vr, 2)}

        spike = turnover[t] / np.median(turnover[pre])
        range_cap = max(MAX_RANGE_MULT * np.median(day_range[pre]), MIN_RANGE_CAP)
        gap = open_[t] / close[t - 1]

        failed = []
        extreme = r < EXTREME_RATIO or r > 1 / EXTREME_RATIO
        if not extreme and (not np.isfinite(tr) or abs(np.log(tr)) > TURNOVER_TOL):
            failed.append("turnover not continuous")
        if spike > MAX_TURNOVER_SPIKE:
            failed.append(f"turnover spiked {spike:.1f}x on the day")
        if day_range[t] > range_cap:
            failed.append(f"wide intraday range ({day_range[t] * 100:.1f}%)")
        if abs(np.log(gap / r)) > GAP_TOL:
            failed.append("open did not gap to the new level")
        if failed:
            events.append({**base, "confidence": "REAL MOVE", "factor": np.nan,
                           "note": "; ".join(failed) + " — treated as genuine price action"})
            continue

        c_price, c_vol = snap(r, PRICE_SNAP_TOL), snap(1 / vr, VOLUME_SNAP_TOL)
        if c_price and c_vol and abs(np.log(c_price / c_vol)) < 1e-9:
            mild = AUTO_ACCEPT_MAX_FACTOR < c_price < 1 / AUTO_ACCEPT_MAX_FACTOR
            events.append({**base, "confidence": "MEDIUM" if mild else "HIGH", "factor": c_price,
                           "note": ("mild ratio overlaps ordinary large moves — confirm on NSE corporate actions"
                                    if mild else "price and volume agree on a clean ratio")})
        elif c_price or c_vol:
            events.append({**base, "confidence": "MEDIUM", "factor": c_price or c_vol,
                           "note": "only one of price/volume matches a clean ratio — verify"})
        else:
            events.append({**base, "confidence": "MANUAL", "factor": round(r, 4),
                           "note": "non-standard ratio (demerger?) — replace factor with exchange ratio"})
    return events


def inspect(bhavcopy: pd.DataFrame, symbol: str, day: pd.Timestamp) -> None:
    df = bhavcopy[bhavcopy["symbol"] == symbol].sort_values("date").reset_index(drop=True)
    hits = df.index[df["date"] == day]
    if len(hits) == 0:
        print(f"{symbol}: no row on {day.date()}")
        return
    i = hits[0]
    window = df.loc[max(0, i - 3):i + 3, ["date", "open", "high", "low", "close", "volume", "turnover"]].copy()
    window["close/prev"] = (df["close"] / df["close"].shift(1)).loc[window.index].round(4)
    print(window.to_string(index=False))
    verdicts = [e for e in detect_symbol(df) if e["ex_date"] == day]
    if verdicts:
        v = verdicts[0]
        print(f"\ndetector: {v['confidence']} (factor {v['factor']}) — {v['note']}")
    else:
        print("\ndetector: not a candidate (move < 12% or window too short)")


def main():
    ap = argparse.ArgumentParser(description="Detect unadjusted corporate actions in bhavcopy")
    ap.add_argument("--tickers", nargs="+", metavar="TICKER")
    ap.add_argument("--inspect", nargs=2, metavar=("TICKER", "DATE"),
                    help="print raw rows around one date plus the detector's verdict, then exit")
    ap.add_argument("--accept-high", action="store_true",
                    help="merge HIGH-confidence rows into config/corporate_actions.csv")
    args = ap.parse_args()
    tickers = [t.upper() for t in args.tickers] if args.tickers else NIFTY50_TICKERS

    bhavcopy = load_bhavcopy()
    if args.inspect:
        inspect(bhavcopy, args.inspect[0].upper(), pd.Timestamp(args.inspect[1]))
        return
    rows = []
    for symbol in tickers:
        df = bhavcopy[bhavcopy["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        if df.empty:
            logger.warning("%s: not in bhavcopy", symbol)
            continue
        rows += [{"symbol": symbol, **e} for e in detect_symbol(df)]

    if not rows:
        logger.info("No candidate events found.")
        return
    found = pd.DataFrame(rows).sort_values(["confidence", "symbol", "ex_date"])
    show = found.copy()
    show["ex_date"] = show["ex_date"].dt.date
    print(show[["confidence", "symbol", "ex_date", "price_ratio", "volume_ratio",
                "turnover_ratio", "factor", "note"]].to_string(index=False))

    proposals = found[found["confidence"] != "REAL MOVE"]
    ACTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    found[["symbol", "ex_date", "factor", "confidence", "note"]].to_csv(PROPOSED_PATH, index=False)
    logger.info("Wrote %d candidate(s) to %s (%d proposable, %d REAL MOVE)",
                len(found), PROPOSED_PATH, len(proposals), len(found) - len(proposals))

    if args.accept_high:
        high = proposals[proposals["confidence"] == "HIGH"][["symbol", "ex_date", "factor"]].copy()
        high["note"] = "auto-detected HIGH"
        if ACTIONS_PATH.exists():
            existing = pd.read_csv(ACTIONS_PATH, parse_dates=["ex_date"])
            high = pd.concat([existing, high], ignore_index=True)
        merged = (high.drop_duplicates(["symbol", "ex_date"], keep="first")
                  .sort_values(["symbol", "ex_date"]))
        merged.to_csv(ACTIONS_PATH, index=False)
        logger.info("%s now holds %d action(s)", ACTIONS_PATH, len(merged))
    manual = proposals[proposals["confidence"].isin(["MEDIUM", "MANUAL"])]
    if len(manual):
        logger.warning("%d MEDIUM/MANUAL row(s) need your review before adding to %s",
                       len(manual), ACTIONS_PATH)


if __name__ == "__main__":
    main()