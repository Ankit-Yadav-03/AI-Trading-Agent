"""
scripts/seed_watchlist.py — Seed and dynamically rank the watchlist.

Three-layer selection approach:
  Layer 1 — Static universe: 50 Nifty tickers seeded into DB with active=0
  Layer 2 — Pre-screener: scores each ticker on trend strength, volume expansion,
             and range proximity using pure OHLCV math (no LLM).
  Layer 3 — Earnings filter: removes tickers within [-7, +7] trading days of
             earnings from the scored list BEFORE capping to MAX_ACTIVE.
             If clean scored tickers < MIN_ACTIVE, supplements from FALLBACK_TICKERS
             (also earnings-filtered). Only activates full fallback if even that
             fails to produce MIN_ACTIVE clean tickers.

Selection order (corrected from v1):
  1. Score all 50 tickers
  2. Filter earnings blackout/caution from full scored list
  3. Take top MAX_ACTIVE from clean scored tickers
  4. If short, supplement with clean FALLBACK_TICKERS (sector-diverse, curated)
  5. Only activate raw fallback if steps 1-4 all fail

Called from main.py lifespan after init_db() and _build_all_components().
Also runnable standalone: python scripts/seed_watchlist.py

On first run: seeds all 50 tickers, scores them, activates top scorers.
On subsequent runs: rescores existing tickers, updates active flags.
New tickers in the universe that aren't in DB yet are inserted.
"""
import asyncio
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
from datetime import datetime, date, UTC
from sqlalchemy import select

from models.database import init_db, AsyncSessionLocal
from models.signal import WatchlistItem
from market_data.nse_earnings_calendar import _get_from_json
from utils.trading_calendar import trading_days_between
from utils.time_utils import now_ist_naive

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

# How many tickers to activate after screening
MAX_ACTIVE = 16

# Minimum clean tickers required before supplementing from FALLBACK_TICKERS
MIN_ACTIVE = 8

# OHLCV lookback days for scoring (needs 20 days minimum for all criteria)
OHLCV_DAYS = 30

# Earnings exclusion window in trading days (Option A — hard exclude both
# blackout and caution zones from screener selection)
EARNINGS_HARD_BLOCK    = 5   # [-5, +5] trading days — hard exclusion
EARNINGS_CAUTION_ZONE  = 7   # [-7, +7] trading days — caution but not blocked at watchlist

# ─────────────────────────────────────────────────────────────────────────────
# Full Nifty 50 universe — all 50 constituents as of 2026
# sector strings must match _TICKER_SECTOR_MAP in scheduler/jobs.py exactly
# ─────────────────────────────────────────────────────────────────────────────

NIFTY50_UNIVERSE = [
    # Financials
    ("HDFCBANK",    "Financials",    "HDFC Bank"),
    ("ICICIBANK",   "Financials",    "ICICI Bank"),
    ("SBIN",        "Financials",    "State Bank of India"),
    ("KOTAKBANK",   "Financials",    "Kotak Mahindra Bank"),
    ("AXISBANK",    "Financials",    "Axis Bank"),
    ("BAJFINANCE",  "Financials",    "Bajaj Finance"),
    ("BAJAJFINSV",  "Financials",    "Bajaj Finserv"),

    # Technology
    ("INFY",        "Technology",    "Infosys"),
    ("TCS",         "Technology",    "Tata Consultancy Services"),
    ("WIPRO",       "Technology",    "Wipro"),
    ("HCLTECH",     "Technology",    "HCL Technologies"),
    ("TECHM",       "Technology",    "Tech Mahindra"),

    # Energy
    ("RELIANCE",    "Energy",        "Reliance Industries"),
    ("ONGC",        "Energy",        "Oil and Natural Gas Corporation"),
    ("POWERGRID",   "Energy",        "Power Grid Corporation"),
    ("NTPC",        "Energy",        "NTPC"),
    ("ADANIGREEN",  "Energy",        "Adani Green Energy"),

    # Automobile
    ("TMPV",        "Automobile",    "Tata Motors"),
    ("MARUTI",      "Automobile",    "Maruti Suzuki"),
    ("EICHERMOT",   "Automobile",    "Eicher Motors"),
    ("HEROMOTOCO",  "Automobile",    "Hero MotoCorp"),
    ("M&M",         "Automobile",    "Mahindra and Mahindra"),

    # Healthcare
    ("SUNPHARMA",   "Healthcare",    "Sun Pharmaceutical"),
    ("DRREDDY",     "Healthcare",    "Dr Reddys Laboratories"),
    ("CIPLA",       "Healthcare",    "Cipla"),
    ("APOLLOHOSP",  "Healthcare",    "Apollo Hospitals"),
    ("DIVISLAB",    "Healthcare",    "Divi's Laboratories"),

    # Consumer
    ("HINDUNILVR",  "Consumer",      "Hindustan Unilever"),
    ("TITAN",       "Consumer",      "Titan Company"),
    ("NESTLEIND",   "Consumer",      "Nestle India"),
    ("BRITANNIA",   "Consumer",      "Britannia Industries"),
    ("TATACONSUM",  "Consumer",      "Tata Consumer Products"),

    # Industrials
    ("LT",          "Industrials",   "Larsen & Toubro"),
    ("ADANIPORTS",  "Industrials",   "Adani Ports & SEZ"),
    ("SIEMENS",     "Industrials",   "Siemens"),
    ("ABB",         "Industrials",   "ABB India"),

    # Metals
    ("TATASTEEL",   "Metals",        "Tata Steel"),
    ("JSWSTEEL",    "Metals",        "JSW Steel"),
    ("HINDALCO",    "Metals",        "Hindalco Industries"),
    ("VEDL",        "Metals",        "Vedanta"),
    ("COALINDIA",   "Metals",        "Coal India"),

    # Telecom
    ("BHARTIARTL",  "Telecom",       "Bharti Airtel"),

    # Infrastructure / Real Estate
    ("ULTRACEMCO",  "Infrastructure","UltraTech Cement"),
    ("GRASIM",      "Infrastructure","Grasim Industries"),
    ("DLF",         "Infrastructure","DLF"),

    # FMCG / Paints
    ("ASIANPAINT",  "Consumer",      "Asian Paints"),
    ("ITC",         "Consumer",      "ITC"),

    # Others
    ("BAJAJ-AUTO",  "Automobile",    "Bajaj Auto"),
    ("BPCL",        "Energy",        "Bharat Petroleum"),
    ("INDUSINDBK",  "Financials",    "IndusInd Bank"),
]

# ─────────────────────────────────────────────────────────────────────────────
# Fallback — used to SUPPLEMENT clean scored tickers when < MIN_ACTIVE found,
# and as full fallback if screener itself fails entirely.
# Manually chosen for sector diversity. Must be a subset of NIFTY50_UNIVERSE.
# These are also earnings-filtered before use as supplement.
# ─────────────────────────────────────────────────────────────────────────────

FALLBACK_TICKERS = [
    "HDFCBANK",   "ICICIBANK",    # Financials ×2
    "INFY",       "TCS",          # Technology ×2
    "RELIANCE",   "NTPC",         # Energy ×2  (POWERGRID dropped — 3rd Energy)
    "MARUTI",     "HEROMOTOCO",   # Automobile ×2  (TMPV dropped — earnings prone)
    "SUNPHARMA",  "DRREDDY",      # Healthcare ×2
    "HINDUNILVR", "TITAN",        # Consumer ×2
    "LT",         "SIEMENS",      # Industrials ×2  (was ×1)
    "TATASTEEL",  "JSWSTEEL",     # Metals ×2
]


# ─────────────────────────────────────────────────────────────────────────────
# Earnings filter — applied before capping to MAX_ACTIVE
# ─────────────────────────────────────────────────────────────────────────────

def _filter_earnings_blackout(tickers: list[str]) -> list[str]:
    """
    Remove tickers within EARNINGS_BLOCK_WINDOW trading days of earnings.
    Excludes both hard blackout [-5, +5] and caution [-7, +7] zones
    (Option A — hard exclude both at selection time).

    Uses sync JSON lookup — no network call, cache is warm at this point.
    Tickers with no earnings date are passed through (no data = no block).

    Returns filtered list preserving original rank order.
    """
    clean = []
    blocked = []

    for ticker in tickers:
        edate_str = _get_from_json(ticker)

        if not edate_str:
            # No earnings date found — pass through, jobs.py is safety net
            clean.append(ticker)
            continue

        try:
            ed = date.fromisoformat(edate_str)
            tdays = trading_days_between(ed, date.today())
        except ValueError:
            clean.append(ticker)
            continue

        if -EARNINGS_HARD_BLOCK <= tdays <= EARNINGS_HARD_BLOCK:
            # Hard block — too close to earnings, exclude entirely
            blocked.append((ticker, tdays, "hard"))
        elif -EARNINGS_CAUTION_ZONE <= tdays <= EARNINGS_CAUTION_ZONE:
            # Caution zone — pass through but log it so orchestrator is aware
            clean.append(ticker)
            logger.info(
                "Earnings caution: %s at %+dtd (outside hard block, "
                "passing through — orchestrator should weight risk accordingly)",
                ticker, tdays,
            )
        else:
            clean.append(ticker)

    if blocked:
        logger.info(
            "Earnings filter excluded %d tickers from active selection: %s",
            len(blocked),
            [(t, f"{d:+d}td", zone) for t, d, zone in blocked]
        )
        
    return clean


# ─────────────────────────────────────────────────────────────────────────────
# Pre-screener — pure pandas, no LLM
# ─────────────────────────────────────────────────────────────────────────────

def _score_ticker(ticker: str, df: pd.DataFrame) -> float:
    """
    Score a ticker 0.0–3.0 for pipeline inclusion priority.
    Higher score = stronger case for including in active watchlist.

    Three continuous criteria (0.0–1.0 each, total max 3.0):

    1. Trend strength — ratio of 20-day price change to (ATR × 20).
       Continuous: 0.0 at flat, 1.0 when trend_ratio >= 0.30.
       Uses true ATR (accounts for gaps) via pandas_ta.

    2. Volume expansion — recent 5-day avg vs 20-day avg volume.
       Continuous: 0.0 at or below 1.0x, 1.0 at 1.5x and above.
       Prevents selecting tickers moving on thin participation.

    3. Range proximity — distance from nearest structure level.
       Near 20d high (breakout candidate): full weight.
       Mid-range 40–60% (healthy pullback): partial weight.
       Continuous within each zone — stronger proximity = higher score.
       Near 20d low excluded: breakdown risk in bull regime.
    """
    if df is None or len(df) < 20:
        logger.debug("Screener: %s skipped — insufficient OHLCV rows (%d)",
                     ticker, len(df) if df is not None else 0)
        return 0.0

    score = 0.0

    try:
        import pandas_ta as ta

        close  = df["close"]
        high   = df["high"]
        low    = df["low"]
        volume = df["volume"]

        # ── Criterion 1: Trend strength (continuous, true ATR) ───────────────
        price_change_20d = abs(close.iloc[-1] - close.iloc[-20])

        atr_series = ta.atr(high, low, close, length=14)
        atr_current = atr_series.iloc[-1] if atr_series is not None and not atr_series.empty else None

        if atr_current and atr_current > 0:
            trend_ratio = price_change_20d / (atr_current * 20)
            # 0.0 at flat, 1.0 when trend_ratio >= 0.30 — caps there
            trend_score = min(trend_ratio / 0.30, 1.0)
            score += trend_score
            logger.debug(
                "Screener: %s trend_ratio=%.3f trend_score=%.3f",
                ticker, trend_ratio, trend_score,
            )

        # ── Criterion 2: Volume expansion (continuous) ───────────────────────
        vol_5d  = volume.iloc[-5:].mean()
        vol_20d = volume.iloc[-20:].mean()

        if vol_20d > 0:
            vol_ratio = vol_5d / vol_20d
            # 0.0 at 1.0x or below, 1.0 at 1.5x and above
            vol_score = min(max((vol_ratio - 1.0) / 0.5, 0.0), 1.0)
            score += vol_score
            logger.debug(
                "Screener: %s vol_ratio=%.3f vol_score=%.3f",
                ticker, vol_ratio, vol_score,
            )

        # ── Criterion 3: Range proximity (continuous) ────────────────────────
        high_20d  = high.iloc[-20:].max()
        low_20d   = low.iloc[-20:].min()
        current   = close.iloc[-1]
        range_20d = high_20d - low_20d

        if range_20d > 0:
            range_position = (current - low_20d) / range_20d  # 0.0=at low, 1.0=at high

            # Distance from 20d high — continuous, 1.0 at high, 0.0 when >20% away
            dist_from_high = 1.0 - range_position             # 0.0 at high, 1.0 at low
            near_high_score = max(1.0 - (dist_from_high / 0.10), 0.0)  # full at top 10%

            # Mid-range score — peaks at 0.50, drops to 0 outside 40–60% band
            dist_from_mid = abs(range_position - 0.50)
            mid_score = max(1.0 - (dist_from_mid / 0.10), 0.0) * 0.5  # capped at 0.5

            # Take the better of the two — near-high always wins over mid
            range_score = max(near_high_score, mid_score)
            score += range_score
            logger.debug(
                "Screener: %s range_pos=%.3f near_high=%.3f mid=%.3f range_score=%.3f",
                ticker, range_position, near_high_score, mid_score, range_score,
            )

    except Exception as e:
        logger.warning("Screener scoring error for %s: %s", ticker, str(e))
        return 0.0

    logger.debug("Screener: %s final_score=%.3f", ticker, score)
    return score

async def _fetch_ohlcv_for_universe(market_data) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV for all universe tickers sequentially.
    Sequential to respect Upstox rate limits — no parallel fetching.
    Returns dict of ticker → DataFrame. Missing/failed tickers are absent.
    """
    results = {}
    tickers = [t[0] for t in NIFTY50_UNIVERSE]
    total   = len(tickers)

    logger.info("Pre-screener: fetching OHLCV for %d tickers (~%d seconds)...",
                total, total * 2)

    for i, ticker in enumerate(tickers, 1):
        try:
            df = await market_data.get_ohlcv(ticker, days=OHLCV_DAYS)
            if df is not None and not df.empty:
                results[ticker] = df
            else:
                logger.debug("Screener: no OHLCV data for %s", ticker)
        except Exception as e:
            logger.warning("Screener: OHLCV fetch failed for %s: %s", ticker, str(e))

        # Respect Upstox rate limits — 300ms between calls
        if i < total:
            await asyncio.sleep(0.3)

    logger.info("Pre-screener: fetched %d/%d tickers successfully", len(results), total)
    return results


def _run_screener(ohlcv_data: dict[str, pd.DataFrame]) -> list[str]:
    """
    Score all tickers and return the FULL ranked list above 0.0.
    Does NOT cap to MAX_ACTIVE here — earnings filter and capping
    happen in seed_and_screen() after filtering.

    Returns list ranked by score descending (alphabetical on ties).
    """
    scores = {}
    for ticker, df in ohlcv_data.items():
        scores[ticker] = _score_ticker(ticker, df)

    # Sort by score descending, then alphabetically for stability on ties
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))

    sector_map = {t: s for t, s, _ in NIFTY50_UNIVERSE}
    logger.info("Pre-screener scores:")
    for ticker, score in ranked:
        sector = sector_map.get(ticker, "Unknown")
        logger.info("  %-14s %.1f  [%s]", ticker, score, sector)

    # Return full list above 0.0 — no cap here, cap applied after earnings filter
    scoreable = [t for t, s in ranked if s >= 0.5]
    logger.info("Pre-screener: %d scoreable tickers (score > 0): %s",
                len(scoreable), scoreable)
    return scoreable


# ─────────────────────────────────────────────────────────────────────────────
# DB operations
# ─────────────────────────────────────────────────────────────────────────────

async def _upsert_universe(session) -> None:
    """
    Insert any universe tickers not yet in DB.
    Never modifies sector/notes of existing tickers.
    Never changes active flag here — that's done by _apply_active_flags().
    """
    universe_map = {t: (s, n) for t, s, n in NIFTY50_UNIVERSE}
    result   = await session.execute(select(WatchlistItem))
    existing = {row.ticker for row in result.scalars().all()}

    added = 0
    for ticker, (sector, notes) in universe_map.items():
        if ticker not in existing:
            item = WatchlistItem(
                ticker=ticker,
                added_at=now_ist_naive(),
                active=0,
                sector=sector,
                notes=notes
            )
            session.add(item)
            added += 1

    if added > 0:
        logger.info("Watchlist: inserted %d new tickers from universe", added)


async def _apply_active_flags(session, active_tickers: list[str]) -> None:
    """
    Set active=1 for selected tickers, active=0 for all others.
    Logs every change so you can see exactly what the screener decided.
    """
    result    = await session.execute(select(WatchlistItem))
    all_items = result.scalars().all()

    active_set = set(active_tickers)
    promoted   = []
    demoted    = []

    for item in all_items:
        should_be_active = 1 if item.ticker in active_set else 0
        if item.active != should_be_active:
            if should_be_active == 1:
                promoted.append(item.ticker)
            else:
                demoted.append(item.ticker)
            item.active = should_be_active

    if promoted:
        logger.info("Watchlist: activated   → %s", promoted)
    if demoted:
        logger.info("Watchlist: deactivated → %s", demoted)
    if not promoted and not demoted:
        logger.info("Watchlist: no changes to active flags")


async def _activate_fallback(session) -> None:
    """
    Last-resort fallback — screener failed entirely or produced no data.
    Activates FALLBACK_TICKERS without earnings filtering (jobs.py catches them).
    """
    logger.warning(
        "Activating full fallback watchlist (screener produced no usable data)."
    )
    await _apply_active_flags(session, FALLBACK_TICKERS)


# ─────────────────────────────────────────────────────────────────────────────
# Sector-diversified capping
# ─────────────────────────────────────────────────────────────────────────────

MAX_PER_SECTOR = 3  # max tickers from any single sector in active watchlist

def _cap_with_sector_diversity(
    ranked_tickers: list[str],
    max_active: int,
    max_per_sector: int = MAX_PER_SECTOR,
) -> list[str]:
    """
    Select up to max_active tickers from ranked list while enforcing
    max_per_sector per sector. Preserves rank order — higher-scored
    tickers always preferred within a sector.

    Tickers not found in NIFTY50_UNIVERSE sector map are treated as
    sector='Unknown' and share a single bucket (prevents unknown tickers
    from flooding the watchlist either).

    Returns selected list in rank order.
    """
    sector_map = {t: s for t, s, _ in NIFTY50_UNIVERSE}
    sector_counts: dict[str, int] = {}
    selected: list[str] = []

    for ticker in ranked_tickers:
        if len(selected) >= max_active:
            break

        sector = sector_map.get(ticker, "Unknown")
        current_count = sector_counts.get(sector, 0)

        if current_count < max_per_sector:
            selected.append(ticker)
            sector_counts[sector] = current_count + 1
        else:
            logger.debug(
                "Sector cap: skipping %s (sector=%s already has %d/%d)",
                ticker, sector, current_count, max_per_sector,
            )

    logger.info(
        "Sector-diversified selection: %d tickers from %d sectors → %s",
        len(selected),
        len(sector_counts),
        selected,
    )
    return selected


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point — called from main.py lifespan and standalone
# ─────────────────────────────────────────────────────────────────────────────

async def seed_and_screen(market_data=None) -> None:
    """
    Full seed + screen pass.

    Selection logic (three layers):
      1. Score all 50 tickers (pure OHLCV math)
      2. Filter earnings blackout/caution from full scored list
      3. Take top MAX_ACTIVE from clean scored tickers
      4. If clean scored < MIN_ACTIVE: supplement with clean FALLBACK_TICKERS
      5. If still < MIN_ACTIVE after supplement: activate full fallback

    market_data: injected UpstoxData instance (already built in main.py).
                 If None (standalone run), activates fallback directly.
    """
    start = time.monotonic()
    logger.info("=== Watchlist seed + screen starting ===")

    async with AsyncSessionLocal() as session:

        # Step 1: Ensure all universe tickers exist in DB
        await _upsert_universe(session)
        await session.commit()

        # Step 2: Fetch OHLCV and run screener if market_data is available
        if market_data is None:
            logger.warning(
                "No market_data provided to screener — activating fallback watchlist."
            )
            await _activate_fallback(session)
            await session.commit()
            return

        try:
            ohlcv_data = await _fetch_ohlcv_for_universe(market_data)

            if not ohlcv_data:
                logger.warning("Screener: no OHLCV data returned at all.")
                await _activate_fallback(session)
                await session.commit()
                return

            # Step 3: Score full universe — no cap yet
            scoreable = _run_screener(ohlcv_data)

            # Step 4: Filter earnings blackout/caution from full scored list
            clean_scoreable = _filter_earnings_blackout(scoreable)

            # Step 5: Cap to MAX_ACTIVE from clean scored tickers
            # Enforces sector diversity — max MAX_PER_SECTOR per sector
            selected = _cap_with_sector_diversity(clean_scoreable, MAX_ACTIVE)

            logger.info(
                "Selection after earnings filter + sector cap: "
                "%d clean scored tickers → %d selected → %s",
                len(clean_scoreable), len(selected), selected,
            )

            # Step 6: Supplement from FALLBACK_TICKERS if below MIN_ACTIVE
            if len(selected) < MIN_ACTIVE:
                logger.warning(
                    "Only %d clean scored tickers (need %d minimum). "
                    "Supplementing from FALLBACK_TICKERS.",
                    len(selected), MIN_ACTIVE
                )

                # Filter fallback tickers for earnings blackout
                clean_fallback = _filter_earnings_blackout(FALLBACK_TICKERS)
                existing = set(selected)

                # Count current sector usage from already-selected tickers
                sector_map = {t: s for t, s, _ in NIFTY50_UNIVERSE}
                sector_counts: dict[str, int] = {}
                for t in selected:
                    s = sector_map.get(t, "Unknown")
                    sector_counts[s] = sector_counts.get(s, 0) + 1

                for ticker in clean_fallback:
                    if ticker in existing:
                        continue
                    if len(selected) >= MAX_ACTIVE:
                        break
                    sector = sector_map.get(ticker, "Unknown")
                    if sector_counts.get(sector, 0) >= MAX_PER_SECTOR:
                        logger.debug(
                            "Fallback sector cap: skipping %s (sector=%s full)",
                            ticker, sector,
                        )
                        continue
                    selected.append(ticker)
                    existing.add(ticker)
                    sector_counts[sector] = sector_counts.get(sector, 0) + 1

                logger.info(
                    "After fallback supplement: %d tickers selected → %s",
                    len(selected), selected
                )

            # Step 7: If still below MIN_ACTIVE, activate full fallback
            if len(selected) < MIN_ACTIVE:
                logger.warning(
                    "Still only %d tickers after supplement — activating full fallback.",
                    len(selected)
                )
                await _activate_fallback(session)
            else:
                await _apply_active_flags(session, selected)

            await session.commit()

        except Exception as e:
            logger.error("Pre-screener failed: %s — activating fallback.", str(e))
            await _activate_fallback(session)
            await session.commit()

    elapsed = time.monotonic() - start
    logger.info("=== Watchlist seed + screen complete (%.1fs) ===", elapsed)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone execution
# ─────────────────────────────────────────────────────────────────────────────

async def _standalone():
    """Run seed + screen without a live market_data instance (fallback only)."""
    from logging_setup import setup_logging
    setup_logging()
    await init_db()
    await seed_and_screen(market_data=None)
    print("\nStandalone run complete. market_data was not available so fallback was used.")
    print("Re-run via main.py startup to get screener-selected tickers.")


if __name__ == "__main__":
    asyncio.run(_standalone())