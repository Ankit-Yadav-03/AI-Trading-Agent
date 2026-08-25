"""
market_data/nse_delivery.py — NSE Daily Delivery Percentage Fetcher

Source: NSE archives sec_bhavdata_full CSV (available ~6 PM IST after market close)
URL: https://archives.nseindia.com/products/content/sec_bhavdata_full_{DDMMYYYY}.csv

Columns confirmed: SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE,
                   LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY,
                   TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER

Delivery % = genuine institutional/retail accumulation signal
High delivery % = conviction buying, move is sustainable
Low delivery % = speculative intraday, move may not sustain

Cache: in-memory per session — one download per ticker per cycle
"""

import csv
import io
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import httpx

logger = logging.getLogger(__name__)

_IST     = ZoneInfo("Asia/Kolkata")
_BASE_URL = "https://archives.nseindia.com/products/content/sec_bhavdata_full_{date}.csv"
_TIMEOUT  = 20

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept":          "text/html,application/xhtml+xml,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/",
    "Connection":      "keep-alive",
}

# Thresholds
_HIGH_CONVICTION_PCT = 60.0
_LOW_CONVICTION_PCT  = 25.0
_ABOVE_AVG_MARGIN    = 10.0
_BELOW_AVG_MARGIN    = 10.0

# In-memory cache: date_str → {symbol: DeliveryData}
# Avoids re-downloading the same day's file for each ticker in a cycle
_day_cache: dict = {}


@dataclass
class DeliveryData:
    ticker:           str
    delivery_pct:     Optional[float] = None
    delivery_qty:     Optional[int]   = None
    traded_qty:       Optional[int]   = None
    avg_delivery_pct: Optional[float] = None
    delivery_signal:  str             = "unknown"
    vs_avg:           str             = "unknown"
    data_available:   bool            = False


def _safe_float(val) -> Optional[float]:
    try:
        f = float(str(val).replace(",", "").strip())
        return None if f != f else round(f, 2)
    except (ValueError, TypeError):
        return None


def _safe_int(val) -> Optional[int]:
    try:
        return int(float(str(val).replace(",", "").strip()))
    except (ValueError, TypeError):
        return None


def _date_str(dt: datetime) -> str:
    """Format date as DDMMYYYY for NSE URL."""
    return dt.strftime("%d%m%Y")


def _derive_signal(pct: float) -> str:
    if pct >= _HIGH_CONVICTION_PCT:
        return "high_conviction"
    elif pct <= _LOW_CONVICTION_PCT:
        return "low_conviction"
    return "normal"


def _derive_vs_avg(pct: float, avg: Optional[float]) -> str:
    if avg is None:
        return "unknown"
    if pct > avg + _ABOVE_AVG_MARGIN:
        return "above_avg"
    elif pct < avg - _BELOW_AVG_MARGIN:
        return "below_avg"
    return "inline"


def _parse_csv_content(content: str) -> dict:
    """
    Parse sec_bhavdata_full CSV content.
    Returns dict: {symbol_upper: {deliv_pct, deliv_qty, traded_qty}}
    """
    result = {}
    try:
        reader = csv.DictReader(io.StringIO(content))
        for row in reader:
            row = {k.strip(): v for k, v in row.items()}  
            symbol = row.get("SYMBOL", "").strip().upper()
            series = row.get("SERIES", "").strip().upper()
            if not symbol or series != "EQ":
                continue
            deliv_pct = _safe_float(row.get("DELIV_PER"))
            deliv_qty = _safe_int(row.get("DELIV_QTY"))
            traded_qty = _safe_int(row.get("TTL_TRD_QNTY"))
            if deliv_pct is not None:
                result[symbol] = {
                    "deliv_pct":  deliv_pct,
                    "deliv_qty":  deliv_qty,
                    "traded_qty": traded_qty,
                }
    except Exception as e:
        logger.warning("CSV parse failed: %s", e)
    return result


async def _fetch_day_data(date_str: str, client: httpx.AsyncClient) -> dict:
    """
    Fetch and parse sec_bhavdata_full for a given DDMMYYYY date string.
    Returns parsed dict or {} on failure.
    Uses in-memory cache to avoid duplicate downloads.
    """
    global _day_cache
    if date_str in _day_cache:
        return _day_cache[date_str]

    url = _BASE_URL.format(date=date_str)
    try:
        r = await client.get(url, headers=_NSE_HEADERS)
        if r.status_code == 200:
            parsed = _parse_csv_content(r.text)
            _day_cache[date_str] = parsed
            logger.debug(
                "Delivery: fetched %s — %d EQ symbols",
                date_str, len(parsed)
            )
            return parsed
        else:
            logger.debug("Delivery: HTTP %d for %s", r.status_code, date_str)
            _day_cache[date_str] = {}   # cache miss to avoid retry
            return {}
    except Exception as e:
        logger.debug("Delivery: fetch failed for %s: %s", date_str, e)
        return {}


async def fetch_delivery_data(ticker: str) -> DeliveryData:
    """
    Fetch today's delivery % and 20-day average for a ticker.

    Today's data: sec_bhavdata_full for today (available after ~6 PM IST)
    20-day average: last 20 trading days from same source

    Returns DeliveryData with data_available=False on complete failure.
    Never raises.
    """
    ticker = ticker.upper()

    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT,
            follow_redirects=True
        ) as client:
            now = datetime.now(_IST)

            # Today's delivery data
            today_str  = _date_str(now)
            today_data = await _fetch_day_data(today_str, client)
            today_row  = today_data.get(ticker)

            if today_row is None:
                # Try yesterday — data may not be published yet
                yesterday     = now - timedelta(days=1)
                yesterday_str = _date_str(yesterday)
                yest_data     = await _fetch_day_data(yesterday_str, client)
                today_row     = yest_data.get(ticker)
                if today_row:
                    logger.debug(
                        "Delivery: %s — using yesterday's data (today not yet available)",
                        ticker
                    )

            if today_row is None:
                logger.debug("Delivery: no data for %s", ticker)
                return DeliveryData(ticker=ticker, data_available=False)

            # 20-day average — fetch last 30 weekdays, collect up to 20 valid days
            avg_values = []
            offset     = 1
            checked    = 0
            while len(avg_values) < 20 and checked < 40:
                past_date = now - timedelta(days=offset)
                if past_date.weekday() >= 5:   # skip weekends
                    offset  += 1
                    checked += 1
                    continue
                past_str  = _date_str(past_date)
                past_data = await _fetch_day_data(past_str, client)
                past_row  = past_data.get(ticker)
                if past_row and past_row["deliv_pct"] is not None:
                    avg_values.append(past_row["deliv_pct"])
                offset  += 1
                checked += 1

            avg = round(sum(avg_values) / len(avg_values), 2) if avg_values else None

            deliv_pct = today_row["deliv_pct"]
            result = DeliveryData(
                ticker=ticker,
                delivery_pct=deliv_pct,
                delivery_qty=today_row["deliv_qty"],
                traded_qty=today_row["traded_qty"],
                avg_delivery_pct=avg,
                delivery_signal=_derive_signal(deliv_pct),
                vs_avg=_derive_vs_avg(deliv_pct, avg),
                data_available=True
            )

            logger.info(
                "Delivery: %s pct=%.1f%% avg=%s signal=%s vs_avg=%s",
                ticker,
                deliv_pct,
                f"{avg:.1f}%" if avg else "N/A",
                result.delivery_signal,
                result.vs_avg
            )
            return result

    except Exception as e:
        logger.warning("fetch_delivery_data failed for %s: %s", ticker, e)
        return DeliveryData(ticker=ticker, data_available=False)