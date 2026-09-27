"""
market_data/upstox_data.py — UpstoxData(MarketDataInterface)

Uses Upstox REST APIs directly via httpx — NOT the upstox_client SDK.
Reason: the SDK wraps v2 endpoints and uses Configuration(sandbox=True)
internally which blocks all data APIs in sandbox mode. The v3 REST
endpoints work independently with just the Analytics Token as Bearer header.

APIs used (all verified against Upstox v3 docs):

Historical candle data (v3):
  GET https://api.upstox.com/v3/historical-candle/{instrument_key}/{unit}/{interval}/{to}/{from}
  unit: "days", "weeks", "months"
  interval: 1 (for daily)
  No Authorization header required for historical data (public endpoint)
  Days data available from January 2000

LTP quotes (v3):
  GET https://api.upstox.com/v2/market-quote/ltp?instrument_key={key}
  Requires: Authorization: Bearer {analytics_token}

Market status:
  GET https://api.upstox.com/v2/market/status/NSE
  Requires: Authorization: Bearer {analytics_token}
  Supported by Analytics Token per official docs

Sector index performance:
  Uses historical candle v3 with NSE_INDEX instrument keys
  No Authorization required

Fundamentals:
  GET https://api.upstox.com/v2/instruments/fundamentals/{isin}
  Requires: Authorization: Bearer {analytics_token}

Instrument key format: "NSE_EQ|<ISIN>"
Ticker → instrument_key loaded from config/nse_instruments.json
"""
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import httpx
import feedparser
import pandas as pd

from utils.time_utils import now_ist_naive, now_ist
from market_data.base import MarketDataInterface, FundamentalData, NewsItem

logger = logging.getLogger(__name__)

_BASE_V2 = "https://api.upstox.com/v2"
_BASE_V3 = "https://api.upstox.com/v3"
_TIMEOUT = 20

# NSE sector index instrument keys — verified from Upstox instruments master
_NSE_SECTOR_INDICES = {
    "Technology":        "NSE_INDEX|Nifty IT",
    "Financials":        "NSE_INDEX|Nifty Bank",
    "Pharma/Healthcare": "NSE_INDEX|Nifty Pharma",
    "Consumer Goods":    "NSE_INDEX|Nifty FMCG",
    "Auto":              "NSE_INDEX|Nifty Auto",
    "Metals":            "NSE_INDEX|Nifty Metal",
    "Media":             "NSE_INDEX|Nifty Media",
    "PSU Bank":          "NSE_INDEX|Nifty PSU Bank",
    "Realty":            "NSE_INDEX|Nifty Realty",
    "Infrastructure":    "NSE_INDEX|Nifty Infra",
}

_TICKER_TO_COMPANY_NAME = {
    # Original 9
    "RELIANCE":    "Reliance Industries",
    "INFY":        "Infosys",
    "HDFCBANK":    "HDFC Bank",
    "ICICIBANK":   "ICICI Bank",
    "SBIN":        "State Bank of India",
    "TMPV":        "Tata Motors",
    "SUNPHARMA":   "Sun Pharmaceutical",
    "LT":          "Larsen Toubro",
    "ADANIPORTS":  "Adani Ports",
    "TITAN":       "Titan Company",
    # Full Nifty 50 universe additions
    "KOTAKBANK":   "Kotak Mahindra Bank",
    "AXISBANK":    "Axis Bank",
    "BAJFINANCE":  "Bajaj Finance",
    "BAJAJFINSV":  "Bajaj Finserv",
    "TCS":         "Tata Consultancy Services",
    "WIPRO":       "Wipro",
    "HCLTECH":     "HCL Technologies",
    "TECHM":       "Tech Mahindra",
    "ONGC":        "Oil Natural Gas Corporation ONGC",
    "POWERGRID":   "Power Grid Corporation",
    "NTPC":        "NTPC",
    "ADANIGREEN":  "Adani Green Energy",
    "MARUTI":      "Maruti Suzuki",
    "EICHERMOT":   "Eicher Motors",
    "HEROMOTOCO":  "Hero MotoCorp",
    "M&M":         "Mahindra Mahindra",
    "BAJAJ-AUTO":  "Bajaj Auto",
    "DRREDDY":     "Dr Reddys Laboratories",
    "CIPLA":       "Cipla",
    "APOLLOHOSP":  "Apollo Hospitals",
    "DIVISLAB":    "Divis Laboratories",
    "HINDUNILVR":  "Hindustan Unilever",
    "NESTLEIND":   "Nestle India",
    "BRITANNIA":   "Britannia Industries",
    "TATACONSUM":  "Tata Consumer Products",
    "SIEMENS":     "Siemens India",
    "ABB":         "ABB India",
    "TATASTEEL":   "Tata Steel",
    "JSWSTEEL":    "JSW Steel",
    "HINDALCO":    "Hindalco Industries",
    "VEDL":        "Vedanta",
    "COALINDIA":   "Coal India",
    "BHARTIARTL":  "Bharti Airtel",
    "ULTRACEMCO":  "UltraTech Cement",
    "GRASIM":      "Grasim Industries",
    "DLF":         "DLF",
    "ASIANPAINT":  "Asian Paints",
    "ITC":         "ITC",
    "BPCL":        "Bharat Petroleum",
    "INDUSINDBK":  "IndusInd Bank",
}

# Google News RSS — per-ticker query URL template
# Returns up to 100 results, India locale, no API key required
_GOOGLE_NEWS_RSS = (
    "https://news.google.com/rss/search"
    "?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
)
 
# Business Standard markets feed — pool for general market context
_BS_MARKETS_RSS = "https://www.business-standard.com/rss/markets-106.rss"
 
# Per-ticker search queries for Google News
# Quoted company name + NSE gives best precision
_TICKER_NEWS_QUERY: dict[str, str] = {
    "RELIANCE":   '"Reliance Industries" NSE',
    "INFY":       '"Infosys" NSE stock',
    "HDFCBANK":   '"HDFC Bank" NSE',
    "ICICIBANK":  '"ICICI Bank" NSE',
    "SBIN":       '"State Bank of India" OR "SBI" NSE stock',
    "TCS":        '"Tata Consultancy Services" OR "TCS" NSE',
    "WIPRO":      '"Wipro" NSE stock',
    "HCLTECH":    '"HCL Technologies" NSE',
    "TECHM":      '"Tech Mahindra" NSE',
    "KOTAKBANK":  '"Kotak Mahindra Bank" NSE',
    "AXISBANK":   '"Axis Bank" NSE',
    "INDUSINDBK": '"IndusInd Bank" NSE',
    "BAJFINANCE": '"Bajaj Finance" NSE',
    "BAJAJFINSV": '"Bajaj Finserv" NSE',
    "ONGC":       '"ONGC" OR "Oil and Natural Gas" NSE',
    "BPCL":       '"Bharat Petroleum" OR "BPCL" NSE',
    "POWERGRID":  '"Power Grid Corporation" NSE',
    "NTPC":       '"NTPC" NSE stock',
    "ADANIGREEN": '"Adani Green" NSE',
    "TMPV":       '"Tata Motors Passenger Vehicles" NSE',
    "MARUTI":     '"Maruti Suzuki" NSE',
    "BAJAJ-AUTO": '"Bajaj Auto" NSE',
    "HEROMOTOCO": '"Hero MotoCorp" NSE',
    "EICHERMOT":  '"Eicher Motors" OR "Royal Enfield" NSE',
    "M&M":        '"Mahindra" NSE stock',
    "SUNPHARMA":  '"Sun Pharma" OR "Sun Pharmaceutical" NSE',
    "DRREDDY":    '"Dr Reddys" OR "Dr. Reddy" NSE',
    "CIPLA":      '"Cipla" NSE stock',
    "APOLLOHOSP": '"Apollo Hospitals" NSE',
    "DIVISLAB":   '"Divis Laboratories" NSE',
    "HINDUNILVR": '"Hindustan Unilever" OR "HUL" NSE',
    "ITC":        '"ITC" NSE stock',
    "NESTLEIND":  '"Nestle India" NSE',
    "BRITANNIA":  '"Britannia" NSE stock',
    "TATACONSUM": '"Tata Consumer" NSE',
    "LT":         '"Larsen Toubro" OR "L&T" NSE',
    "ADANIPORTS": '"Adani Ports" NSE',
    "SIEMENS":    '"Siemens India" NSE',
    "ABB":        '"ABB India" NSE',
    "TATASTEEL":  '"Tata Steel" NSE',
    "JSWSTEEL":   '"JSW Steel" NSE',
    "HINDALCO":   '"Hindalco" NSE stock',
    "VEDL":       '"Vedanta" NSE stock',
    "COALINDIA":  '"Coal India" NSE',
    "BHARTIARTL": '"Bharti Airtel" OR "Airtel" NSE',
    "ULTRACEMCO": '"UltraTech Cement" NSE',
    "GRASIM":     '"Grasim" NSE stock',
    "DLF":        '"DLF" NSE stock',
    "ASIANPAINT": '"Asian Paints" NSE',
}

_NIFTY50_KEY = "NSE_INDEX|Nifty 50"

_INSTRUMENTS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "config", "nse_instruments.json"
)


def _auth_headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json"
    }


def _parse_candles_to_df(candles: list) -> pd.DataFrame:
    """
    Parse Upstox v3 candle array into a normalised DataFrame.
    Candle format: [timestamp, open, high, low, close, volume, oi]
    """
    if not candles:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    rows = []
    for c in candles:
        try:
            rows.append({
                "date":   pd.to_datetime(c[0]).tz_localize(None),
                "open":   float(c[1]),
                "high":   float(c[2]),
                "low":    float(c[3]),
                "close":  float(c[4]),
                "volume": int(c[5])
            })
        except (IndexError, TypeError, ValueError) as e:
            logger.debug("Skipping malformed candle: %s — %s", c, str(e))

    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(rows)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def _safe_float(value) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _infer_sentiment(headline: str) -> Optional[str]:
    if not headline:
        return None
    h = headline.lower()
    positive = ["beats", "surges", "rallies", "rises", "gains", "profit",
                "growth", "strong", "upgrade", "bullish", "record", "jumps"]
    negative = ["drops", "falls", "decline", "loss", "miss", "weak",
                "downgrade", "bearish", "warning", "cut", "plunges", "crash"]
    pos = sum(1 for w in positive if w in h)
    neg = sum(1 for w in negative if w in h)
    if pos > neg:
        return "positive"
    elif neg > pos:
        return "negative"
    return "neutral"


class UpstoxData(MarketDataInterface):
    """
    Market data implementation using Upstox REST APIs directly via httpx.
    Uses Analytics Token (1-year validity) for all authenticated endpoints.
    Historical candle data v3 requires no auth header (public endpoint).
    """

    def __init__(self, access_token: str, news_api_key: str = ""):
        self._token = access_token
        self._instruments_map = self._load_instruments()
        self._newsapi_client = None

        if news_api_key:
            try:
                from newsapi import NewsApiClient
                self._newsapi_client = NewsApiClient(api_key=news_api_key)
                logger.info("NewsAPI client initialized for Upstox data")
            except ImportError:
                logger.warning("newsapi-python not installed — news unavailable")
            except Exception as e:
                logger.warning("NewsAPI init failed: %s", str(e))

        logger.info(
            "UpstoxData initialized. Instruments loaded: %d", len(self._instruments_map)
        )

    def _load_instruments(self) -> dict:
        if not os.path.exists(_INSTRUMENTS_FILE):
            logger.warning(
                "nse_instruments.json not found at %s. "
                "Run: python scripts/download_instruments.py",
                _INSTRUMENTS_FILE
            )
            return {}
        try:
            with open(_INSTRUMENTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info("Loaded %d NSE instruments", len(data))
            return data
        except Exception as e:
            logger.error("Failed to load instruments file: %s", str(e))
            return {}

    def get_instrument_key(self, ticker: str) -> Optional[str]:
        key = self._instruments_map.get(ticker.upper())
        if not key:
            logger.warning("No instrument_key for ticker '%s'", ticker)
        return key

    def _date_str(self, d: datetime) -> str:
        return d.strftime("%Y-%m-%d")

    # ─────────────────────────────────────────────────────────────────────────
    # Historical OHLCV — v3 REST, no auth required
    # ─────────────────────────────────────────────────────────────────────────

    async def _fetch_candles(
        self,
        instrument_key: str,
        from_date: datetime,
        to_date: datetime
    ) -> list:
        """
        Fetch daily candles via Upstox v3 historical candle REST endpoint.
        No Authorization header needed — public endpoint per Upstox docs.
        URL: GET /v3/historical-candle/{instrument_key}/days/1/{to}/{from}
        """
        # URL-encode the pipe character in instrument_key
        encoded_key = instrument_key.replace("|", "%7C")
        url = (
            f"{_BASE_V3}/historical-candle"
            f"/{encoded_key}/days/1"
            f"/{self._date_str(to_date)}"
            f"/{self._date_str(from_date)}"
        )
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                response = await client.get(
                    url,
                    headers={"Accept": "application/json"}
                )
                if response.status_code == 200:
                    data = response.json()
                    return data.get("data", {}).get("candles", [])
                else:
                    logger.warning(
                        "Candle fetch HTTP %d for %s: %s",
                        response.status_code, instrument_key, response.text[:200]
                    )
                    return []
        except Exception as e:
            logger.error("Candle fetch error for %s: %s", instrument_key, str(e))
            return []

    async def get_ohlcv(self, ticker: str, days: int) -> pd.DataFrame:
        """
        Fetch daily OHLCV for a ticker.
        Upstox v3: max 1 year per request for daily data.
        For days > 365, multiple requests are made in yearly chunks.

        Staleness check: after fetch, validates that the most recent candle
        date is within 2 trading days of today. Daily candle dates ARE
        measurable unlike LTP timestamps — a T-3 candle during market hours
        means indicators are computing on wrong data.
        Logs WARNING on stale data but still returns the DataFrame — callers
        decide whether to abort. A hard rejection here would break the entire
        analysis cycle for a single ticker fetch failure.
        """
        # Maximum allowed gap between today and the most recent candle date.
        # 2 trading days covers: weekends (Sat fetch gets Fri candle = 1 day gap),
        # market holidays (up to 1 holiday + weekend = 3 days max, but we use 2
        # as a conservative signal — 3+ almost certainly means a fetch problem).
        _MAX_CANDLE_AGE_TRADING_DAYS = 2

        start = time.monotonic()
        instrument_key = self.get_instrument_key(ticker)
        if not instrument_key:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        to_date = now_ist_naive()
        all_candles = []
        remaining = days
        chunk_end = to_date

        while remaining > 0:
            chunk_days = min(remaining, 365)
            chunk_start = chunk_end - timedelta(days=chunk_days)
            candles = await self._fetch_candles(instrument_key, chunk_start, chunk_end)
            if candles:
                all_candles.extend(candles)
            remaining -= chunk_days
            chunk_end = chunk_start - timedelta(days=1)
            if remaining > 0:
                await asyncio.sleep(0.3)

        df = _parse_candles_to_df(all_candles)
        df = df.tail(days).reset_index(drop=True)

        # ── Staleness check ───────────────────────────────────────────────────
        # Only meaningful during market hours — candle data is always T-1 before
        # today's session closes. Check that we're not getting T-3 or older.
        if not df.empty:
            most_recent_date = pd.to_datetime(df["date"].iloc[-1]).date()
            today = to_date.date()
            calendar_gap = (today - most_recent_date).days

            # Count approximate trading days in the gap (rough: subtract weekends)
            # Precise holiday calendar not available here — calendar_gap > 3 is
            # a reliable signal of a data problem even accounting for holidays.
            if calendar_gap > 3:
                logger.warning(
                    "OHLCV STALENESS WARNING: ticker=%s most_recent_candle=%s "
                    "today=%s gap=%d calendar_days. "
                    "Indicators will compute on data that is %d days old. "
                    "Check Upstox historical candle API or instrument_key mapping.",
                    ticker, most_recent_date, today, calendar_gap, calendar_gap
                )
            else:
                logger.debug(
                    "OHLCV freshness OK: ticker=%s most_recent_candle=%s gap=%d days",
                    ticker, most_recent_date, calendar_gap
                )
        else:
            logger.warning(
                "OHLCV returned empty DataFrame for ticker=%s — "
                "check instrument_key mapping and Upstox API availability",
                ticker
            )

        latency = (time.monotonic() - start) * 1000
        logger.info(
            "OHLCV fetched: ticker=%s rows=%d latency=%.0fms",
            ticker, len(df), latency
        )
        return df

    # ─────────────────────────────────────────────────────────────────────────
    # Fundamentals — Screener.in (no auth required)
    # Upstox fundamentals API returns 400 with Analytics Token — it requires
    # daily OAuth token which we don't use. Screener.in provides the same
    # data for free with no authentication.
    # ─────────────────────────────────────────────────────────────────────────

    async def get_fundamentals(self, ticker: str) -> FundamentalData:
        """
        Fetch fundamental data from Screener.in public API.
        No authentication required — works with Analytics Token setup.
        Data: PE ratio, market cap, ROE, debt/equity, sector, 52W high/low.
        """
        from market_data.fundamentals_screener import fetch_fundamentals_screener
        return await fetch_fundamentals_screener(ticker)

    # ─────────────────────────────────────────────────────────────────────────
    # News — NewsAPI (Upstox news API is index-level only)
    # ─────────────────────────────────────────────────────────────────────────

    async def get_news(self, ticker: str, hours: int) -> list:
        """
        Fetch news via Google News RSS (per-ticker query) + Business Standard pool.
        Google News RSS: 100 results per ticker, India locale, no API key required.
        Lookback: 7 days for Google News (sorted by relevance not recency),
                  hours parameter for Business Standard pool.
        """
        import urllib.parse

        now = now_ist()
        # Google News sorts by relevance — use 14-day window to avoid
        # dropping all 100 results when most are older than the hours param
        gnews_cutoff = now - timedelta(days=14)
        bs_cutoff = now - timedelta(hours=hours)

        # Company name keywords for title relevance check
        company_name = _TICKER_TO_COMPANY_NAME.get(ticker.upper(), ticker)
        # Build keyword list: company name words + ticker
        name_words = [w.lower() for w in company_name.split() if len(w) > 2]
        ticker_lower = ticker.lower().replace("-", " ").replace("&", "")

        def _is_relevant(title: str) -> bool:
            """Check if headline is actually about this company."""
            t = title.lower()
            # Must contain at least one meaningful name word or ticker
            return (
                any(w in t for w in name_words)
                or ticker_lower in t
                or company_name.lower() in t
            )

        # Build Google News RSS URL
        query = _TICKER_NEWS_QUERY.get(
            ticker.upper(),
            f'"{company_name}" NSE stock'
        )
        encoded_query = urllib.parse.quote(query)
        gnews_url = _GOOGLE_NEWS_RSS.format(query=encoded_query)

        _rss_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0.0.0 Safari/537.36"
            ),
            "Accept": "application/rss+xml, application/xml, */*",
        }

        async def _fetch_feed(url: str) -> list:
            try:
                def _parse(u=url):
                    return feedparser.parse(u, request_headers=_rss_headers)
                feed = await asyncio.to_thread(_parse)
                return feed.entries if feed.entries else []
            except Exception as e:
                logger.debug("RSS fetch failed for %s: %s", url, str(e))
                return []

        results = await asyncio.gather(
            _fetch_feed(gnews_url),
            _fetch_feed(_BS_MARKETS_RSS),
            return_exceptions=True,
        )
        gnews_entries = results[0] if not isinstance(results[0], BaseException) else []
        bs_entries    = results[1] if not isinstance(results[1], BaseException) else []

        seen_urls: set[str] = set()
        news_items: list = []

        def _process_entries(entries: list, source_label: str,
                             cutoff: datetime, check_relevance: bool) -> None:
            for entry in entries:
                title = entry.get("title", "").strip()
                if not title or title == "[Removed]":
                    continue

                # Relevance check — skip articles that don't mention the company
                if check_relevance and not _is_relevant(title):
                    continue

                # Parse publish time
                t = entry.get("published_parsed")
                try:
                    pub_dt = datetime(*t[:6], tzinfo=timezone.utc) if t else now
                except Exception:
                    pub_dt = now

                if pub_dt < cutoff:
                    continue

                url = entry.get("link", "")
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                source = entry.get("source", {})
                source_name = (
                    source.get("title", source_label)
                    if isinstance(source, dict) else source_label
                )

                news_items.append(NewsItem(
                    headline=title,
                    source=source_name,
                    published_at=pub_dt,
                    url=url,
                    sentiment_hint=_infer_sentiment(title)
                ))

        # Google News: ticker-specific query, 7-day window, relevance check on
        _process_entries(gnews_entries, "Google News",
                        cutoff=gnews_cutoff, check_relevance=True)

        # Business Standard: general pool, hours window, relevance check on
        _process_entries(bs_entries, "Business Standard",
                        cutoff=bs_cutoff, check_relevance=True)

        news_items.sort(key=lambda x: x.published_at, reverse=True)
        news_items = news_items[:10]

        logger.info(
            "RSS news: ticker=%s hours=%d gnews_raw=%d bs_raw=%d matched=%d",
            ticker, hours, len(gnews_entries), len(bs_entries), len(news_items)
        )
        return news_items

    # ─────────────────────────────────────────────────────────────────────────
    # Market index — Nifty 50 via v3 candle, no auth
    # ─────────────────────────────────────────────────────────────────────────

    async def get_market_index_data(self, days: int) -> dict:
        """Fetch Nifty 50 daily OHLCV using v3 historical candle endpoint."""
        start = time.monotonic()
        to_date = now_ist_naive()
        from_date = to_date - timedelta(days=days + 5)

        candles = await self._fetch_candles(_NIFTY50_KEY, from_date, to_date)
        df = _parse_candles_to_df(candles)
        df = df.tail(days).reset_index(drop=True)

        pct_1d = pct_5d = current = 0.0
        if len(df) >= 2:
            pct_1d = (df["close"].iloc[-1] - df["close"].iloc[-2]) / df["close"].iloc[-2] * 100
        if len(df) >= 6:
            pct_5d = (df["close"].iloc[-1] - df["close"].iloc[-6]) / df["close"].iloc[-6] * 100
        if not df.empty:
            current = float(df["close"].iloc[-1])

        latency = (time.monotonic() - start) * 1000
        logger.info("Nifty 50 fetched: rows=%d latency=%.0fms", len(df), latency)

        return {
            "ticker": "NIFTY50",
            "data": df,
            "pct_change_1d": round(pct_1d, 3),
            "pct_change_5d": round(pct_5d, 3),
            "current_price": round(current, 2)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Sector performance — NSE_INDEX via v3 candle, no auth
    # ─────────────────────────────────────────────────────────────────────────

    async def get_sector_performance(self) -> dict:
        """Fetch 1-day % change for NSE sector indices via v3 candle endpoint."""
        result = {}
        to_date = now_ist_naive()
        from_date = to_date - timedelta(days=7)

        for sector, instrument_key in _NSE_SECTOR_INDICES.items():
            try:
                candles = await self._fetch_candles(instrument_key, from_date, to_date)
                df = _parse_candles_to_df(candles)
                if len(df) >= 2:
                    pct = (
                        (df["close"].iloc[-1] - df["close"].iloc[-2])
                        / df["close"].iloc[-2] * 100
                    )
                    result[sector] = round(float(pct), 3)
                else:
                    result[sector] = 0.0
                await asyncio.sleep(0.2)
            except Exception as e:
                logger.warning("Sector data failed for %s: %s", sector, str(e))
                result[sector] = 0.0

        logger.info("Sector performance fetched: %d sectors", len(result))
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # LTP — v2 market-quote/ltp, Analytics Token required
    # ─────────────────────────────────────────────────────────────────────────

    async def get_ltp(self, instrument_key: str) -> Optional[float]:
        """
        Fetch Last Traded Price for an instrument.
        Accepts either a resolved instrument_key ("NSE_EQ|INE917I01010")
        or a raw ticker symbol ("BAJAJ-AUTO") — resolves ticker automatically.
        GET /v2/market-quote/ltp?instrument_key={key}

        NOTE: Upstox v2 LTP REST endpoint returns no timestamp — freshness
        cannot be proven from the response alone. Validation applied here:
          - Response key must match expected instrument_key (no silent fallback
            to arbitrary first key when key format changes)
          - Returned price must be >= _LTP_MIN_PRICE_FLOOR (guards against
            zero/near-zero prices that callers may not catch with truthiness checks)
          - All outcomes (price, None, rejection) are logged for forensic trail

        Returns None on any failure — callers must handle None explicitly.
        """
        # Minimum sane price — any Nifty 50 stock below this is a data error
        _LTP_MIN_PRICE_FLOOR = 1.0

        # If caller passed a raw ticker (no pipe character), resolve it first
        if "|" not in instrument_key:
            resolved = self.get_instrument_key(instrument_key)
            if not resolved:
                logger.warning(
                    "LTP: cannot resolve instrument_key for ticker '%s'", instrument_key
                )
                return None
            instrument_key = resolved

        url = f"{_BASE_V2}/market-quote/ltp"
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                response = await client.get(
                    url,
                    params={"instrument_key": instrument_key},
                    headers=_auth_headers(self._token)
                )
                if response.status_code != 200:
                    logger.warning(
                        "LTP HTTP %d for %s: %s",
                        response.status_code, instrument_key, response.text[:200]
                    )
                    return None

                data = response.json().get("data", {})

                # Upstox response uses colon separator in keys (NSE_EQ:ISIN)
                # while our instrument_key uses pipe (NSE_EQ|ISIN).
                # Normalize ONCE: try colon form first (standard response format),
                # then pipe form (in case Upstox normalises it server-side).
                # Only reject if the ISIN portion doesn't match our request.
                response_key_colon = instrument_key.replace("|", ":")
                response_key_pipe  = instrument_key  # original pipe form

                quote = data.get(response_key_colon) or data.get(response_key_pipe)

                if quote is None:
                    available_keys = list(data.keys())
                    if not available_keys:
                        logger.warning(
                            "LTP response empty data dict for %s", instrument_key
                        )
                        return None

                    # Last-resort: if exactly one key returned and its ISIN suffix
                    # matches ours (regardless of separator), use it safely.
                    if len(available_keys) == 1:
                        actual_key = available_keys[0]
                        # Normalise both to pipe form for comparison
                        if actual_key.replace(":", "|") == instrument_key:
                            quote = data[actual_key]
                            logger.debug(
                                "LTP key recovered via normalisation: "
                                "expected '%s' got '%s' for %s",
                                response_key_colon, actual_key, instrument_key
                            )
                        else:
                            logger.warning(
                                "LTP key mismatch for %s: expected '%s' got '%s' — "
                                "ISIN mismatch, refusing to prevent wrong-stock price",
                                instrument_key, response_key_colon, actual_key
                            )
                            return None
                    else:
                        # Multiple keys, none matching — ambiguous response
                        logger.warning(
                            "LTP expected key '%s' not in response for %s. "
                            "Available keys: %s — returning None to prevent ambiguity",
                            response_key_colon, instrument_key, available_keys[:5]
                        )
                        return None

                if not isinstance(quote, dict):
                    logger.warning(
                        "LTP unexpected quote type for %s: %s", instrument_key, type(quote)
                    )
                    return None

                ltp = _safe_float(quote.get("last_price"))

                # Sanity floor — guards against zero/near-zero values that
                # truthiness checks (if ltp) miss for values like 0.001
                if ltp is None:
                    logger.warning(
                        "LTP last_price missing or unparseable for %s: raw=%s",
                        instrument_key, quote.get("last_price")
                    )
                    return None

                if ltp < _LTP_MIN_PRICE_FLOOR:
                    logger.warning(
                        "LTP sanity check FAILED for %s: price=%.4f is below "
                        "floor=%.2f — returning None to prevent zero-price orders",
                        instrument_key, ltp, _LTP_MIN_PRICE_FLOOR
                    )
                    return None

                logger.debug(
                    "LTP fetched: instrument=%s price=%.4f", instrument_key, ltp
                )
                return ltp

        except Exception as e:
            logger.warning("LTP fetch failed for %s: %s", instrument_key, str(e))
            return None