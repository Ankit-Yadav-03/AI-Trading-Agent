"""
market_data/nse_earnings_calendar.py — NSE Earnings Calendar

Fetches upcoming board meeting dates (earnings announcements) from NSE
corporate actions API. No authentication required.

Architecture:
  1. On first call per day: hit NSE API for each watchlist ticker
  2. Cache results in SQLite with 24-hour TTL
  3. On cache hit: return cached value instantly
  4. On any failure: fall back to config/india_earnings.json
  5. Never crashes the cycle — always returns a date or None

Cache sentinel design:
  earnings_date = NULL  → explicitly cached "no data found" (valid miss)
  earnings_date = TEXT  → valid date found
  No row at all         → never fetched (cold cache)

  This three-state design prevents confusing a cached miss (NULL)
  with a cold cache (no row), which was the bug in v1.

Integration with jobs.py:
  1. Replace _days_from_earnings(ticker) with:
         await get_days_to_earnings(ticker)
  2. At startup / daily 8AM, call:
         await refresh_earnings_cache(tickers, client=client)
"""

import json
import logging
import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, date, timezone
from typing import Optional

import httpx
import asyncio

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_NSE_CORP_ACTIONS_URL = (
    "https://www.nseindia.com/api/corporates-corporateActions"
    "?index=equities&symbol={symbol}&subject=Board%20Meeting"
)
_NSE_HOME = "https://www.nseindia.com"
_TIMEOUT   = 12
_CACHE_TTL_HOURS = 24

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/companies-listing/corporate-filings-actions",
    "Connection":      "keep-alive",
}

_PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FALLBACK_JSON = os.path.join(_PROJECT_ROOT, "config", "india_earnings.json")
_CACHE_DB      = os.path.join(_PROJECT_ROOT, "storage", "earnings_cache.db")

# ── One-time DB initialisation (module-level flag) ────────────────────────────

_DB_INITIALISED = False

def _ensure_db():
    """
    Create cache table if it doesn't exist.
    Runs once per process — guarded by module-level flag.
    """
    global _DB_INITIALISED
    if _DB_INITIALISED:
        return
    os.makedirs(os.path.dirname(_CACHE_DB), exist_ok=True)
    conn = sqlite3.connect(_CACHE_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS earnings_cache (
            ticker        TEXT PRIMARY KEY,
            earnings_date TEXT,                -- NULL = confirmed no data; TEXT = ISO date
            fetched_at    TEXT NOT NULL,       -- UTC ISO datetime
            source        TEXT NOT NULL        -- "nse_api" | "json_fallback" | "no_data"
        )
    """)
    conn.commit()
    conn.close()
    _DB_INITIALISED = True


# ── Cache helpers ─────────────────────────────────────────────────────────────

_CACHE_MISS   = object()   # Sentinel: row not found at all (cold cache)
_CACHE_NO_DATA = None      # Cached miss: row exists, earnings_date IS NULL


def _cache_get(ticker: str):
    """
    Three-state cache lookup:
      _CACHE_MISS   → no row, never fetched
      None          → row exists, confirmed no earnings date
      str (ISO)     → valid earnings date, may be stale
    """
    try:
        conn = sqlite3.connect(_CACHE_DB)
        row = conn.execute(
            "SELECT earnings_date, fetched_at FROM earnings_cache WHERE ticker = ?",
            (ticker,)
        ).fetchone()
        conn.close()

        if row is None:
            return _CACHE_MISS  # Cold cache — never fetched

        earnings_date, fetched_at = row
        fetched_dt = datetime.fromisoformat(fetched_at).replace(tzinfo=timezone.utc)
        age_hours  = (datetime.now(timezone.utc) - fetched_dt).total_seconds() / 3600

        if age_hours > _CACHE_TTL_HOURS:
            return _CACHE_MISS  # Stale — treat as cold

        # Fresh row — earnings_date may be None (confirmed miss) or a date string
        return earnings_date  # str | None

    except Exception as e:
        logger.debug("Cache read failed for %s: %s", ticker, e)
        return _CACHE_MISS


def _cache_set(ticker: str, earnings_date: Optional[str], source: str):
    """Write or update cache entry. earnings_date=None means confirmed no data."""
    try:
        conn = sqlite3.connect(_CACHE_DB)
        conn.execute(
            """
            INSERT INTO earnings_cache (ticker, earnings_date, fetched_at, source)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                earnings_date = excluded.earnings_date,
                fetched_at    = excluded.fetched_at,
                source        = excluded.source
            """,
            (ticker, earnings_date, datetime.now(timezone.utc).isoformat(), source)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.debug("Cache write failed for %s: %s", ticker, e)


def _cache_purge_stale():
    """
    Remove rows older than 7 days.
    Called once per refresh_earnings_cache() run — not per request.
    """
    try:
        from datetime import timedelta
        cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        conn = sqlite3.connect(_CACHE_DB)
        deleted = conn.execute(
            "DELETE FROM earnings_cache WHERE fetched_at < ?", (cutoff,)
        ).rowcount
        conn.commit()
        conn.close()
        if deleted:
            logger.debug("Earnings cache: purged %d stale rows", deleted)
    except Exception as e:
        logger.debug("Cache purge failed: %s", e)


# ── JSON fallback ─────────────────────────────────────────────────────────────

def _get_from_json(ticker: str) -> Optional[str]:
    """Return earnings date from india_earnings.json. None if not found."""
    try:
        with open(_FALLBACK_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get(ticker)
    except Exception as e:
        logger.warning("Could not load fallback earnings JSON: %s", e)
        return None


# ── NSE API fetch ─────────────────────────────────────────────────────────────

def _parse_nse_board_meetings(data: list) -> Optional[str]:
    """
    Parse NSE corporate actions list → ISO date string or None.

    NSE response fields:
      exDate / bcStartDt / recordDate  — date in "DD-MMM-YYYY" format
      subject                          — e.g. "Board Meeting", "Financial Results"
      series                           — "EQ" for equity

    Priority: most recent upcoming date → most recent past date (for post-
    earnings window tracking).
    """
    if not data or not isinstance(data, list):
        return None

    today      = date.today()
    candidates = []

    for item in data:
        subject = (item.get("subject") or "").lower()
        series  = (item.get("series")  or "").upper()

        if series not in ("EQ", ""):
            continue
        if not any(kw in subject for kw in (
            "board meeting", "financial result", "quarterly result"
        )):
            continue

        raw_date = (
            item.get("exDate")
            or item.get("bcStartDt")
            or item.get("recordDate")
        )
        if not raw_date:
            continue

        for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
            try:
                candidates.append(datetime.strptime(raw_date.strip(), fmt).date())
                break
            except ValueError:
                continue

    if not candidates:
        return None

    upcoming = [d for d in candidates if d >= today]
    return (min(upcoming) if upcoming else max(candidates)).isoformat()


async def _fetch_from_nse(ticker: str, client: httpx.AsyncClient) -> Optional[str]:
    """
    Fetch board meeting date for a single ticker using a shared client.
    Caller is responsible for providing a client with valid NSE session cookies.
    """
    url = _NSE_CORP_ACTIONS_URL.format(symbol=ticker)
    try:
        response = await client.get(url, headers=_NSE_HEADERS)
        if response.status_code != 200:
            logger.debug("NSE earnings API HTTP %d for %s", response.status_code, ticker)
            return None
        return _parse_nse_board_meetings(response.json())
    except Exception as e:
        logger.debug("NSE earnings fetch failed for %s: %s", ticker, e)
        return None


@asynccontextmanager
async def _nse_session():
    """
    Async context manager that yields an httpx.AsyncClient with a valid
    NSE session cookie. Hits the NSE homepage once per session to obtain
    the cookie — not once per ticker.
    """
    async with httpx.AsyncClient(
        timeout=_TIMEOUT,
        follow_redirects=True
    ) as client:
        try:
            await client.get(_NSE_HOME, headers=_NSE_HEADERS)
        except Exception as e:
            logger.warning("NSE homepage prefetch failed (cookies may be missing): %s", e)
        yield client


# ── Public interface ──────────────────────────────────────────────────────────

async def get_days_to_earnings(ticker: str) -> Optional[int]:
    """
    Drop-in replacement for _days_from_earnings() in jobs.py.

    Returns:
      int  — days between today and earnings date
             Negative = earnings was N days ago
             Positive = earnings is N days away
             Zero     = earnings is today
      None — no earnings date found anywhere

    Lookup order:
      1. SQLite cache (if fresh, avoids all network calls)
      2. NSE API      (single ticker fetch with shared session)
      3. india_earnings.json fallback
    """
    _ensure_db()
    ticker = ticker.upper()

    # 1. Cache lookup
    cached = _cache_get(ticker)

    if cached is not _CACHE_MISS:
        # Cache hit — cached is either None (confirmed no data) or an ISO date str
        if cached is None:
            return None
        try:
            return (date.fromisoformat(cached) - date.today()).days
        except ValueError:
            pass  # Corrupt cache entry — fall through to refresh

    # 2. NSE API (single ticker, own session)
    async with _nse_session() as client:
        nse_date = await _fetch_from_nse(ticker, client)

    if nse_date is not None:
        _cache_set(ticker, nse_date, source="nse_api")
        logger.info("Earnings calendar: %s → %s (NSE API)", ticker, nse_date)
        return (date.fromisoformat(nse_date) - date.today()).days

    # 3. JSON fallback
    json_date = _get_from_json(ticker)
    if json_date:
        _cache_set(ticker, json_date, source="json_fallback")
        logger.info("Earnings calendar: %s → %s (JSON fallback)", ticker, json_date)
        try:
            return (date.fromisoformat(json_date) - date.today()).days
        except ValueError:
            pass

    # Confirmed miss — cache it so we don't hammer NSE next cycle
    _cache_set(ticker, None, source="no_data")
    logger.debug("Earnings calendar: %s → no date found", ticker)
    return None


async def refresh_earnings_cache(
    tickers: list[str],
    concurrency: int = 5
) -> dict:
    """
    Pre-warm the cache for all watchlist tickers concurrently.
    Call this once at system startup or daily at 8 AM before market open.

    Uses a single NSE session (one cookie fetch) for all tickers.
    Concurrency limited to 5 simultaneous requests to avoid NSE rate limiting.

    Returns: {ticker: ISO_date_str or None}
    """
    _ensure_db()
    _cache_purge_stale()

    tickers = [t.upper() for t in tickers]
    results = {}
    semaphore = asyncio.Semaphore(concurrency)

    async def fetch_one(ticker: str, client: httpx.AsyncClient):
        async with semaphore:
            nse_date = await _fetch_from_nse(ticker, client)
            if nse_date:
                _cache_set(ticker, nse_date, source="nse_api")
                results[ticker] = nse_date
            else:
                json_date = _get_from_json(ticker)
                if json_date:
                    _cache_set(ticker, json_date, source="json_fallback")
                    results[ticker] = json_date
                else:
                    _cache_set(ticker, None, source="no_data")
                    results[ticker] = None
            logger.debug("Earnings cache: %s → %s", ticker, results[ticker])

    logger.info("Refreshing earnings cache for %d tickers (concurrency=%d)...",
                len(tickers), concurrency)

    async with _nse_session() as client:
        async with _nse_session() as client:
            results_raw = await asyncio.gather(
                *(fetch_one(t, client) for t in tickers),
                return_exceptions=True
            )
            for ticker, outcome in zip(tickers, results_raw):
                if isinstance(outcome, BaseException):
                    logger.warning(
                        "Earnings cache: fetch_one failed for %s: %s",
                        ticker, outcome
                    )
                    results.setdefault(ticker, None)

    found = sum(1 for v in results.values() if v)
    logger.info("Earnings cache refreshed: %d/%d tickers have dates", found, len(tickers))
    return results


def get_days_to_earnings_sync(ticker: str) -> Optional[int]:
    """
    Synchronous fallback — JSON only, no network call.
    Use only when no event loop is available (e.g. startup before asyncio.run()).
    For all cycle use, call get_days_to_earnings() (async) instead.
    """
    json_date = _get_from_json(ticker.upper())
    if not json_date:
        return None
    try:
        return (date.fromisoformat(json_date) - date.today()).days
    except ValueError:
        return None