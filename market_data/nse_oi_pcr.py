"""
market_data/nse_oi_pcr.py — NSE Options OI and PCR Fetcher

Two signals:
  1. Market-level PCR (Put-Call Ratio) from Nifty options chain
     → MacroAgent: broad market sentiment
  2. Per-stock OI buildup from individual equity options chain
     → TechnicalAgent: stock-specific institutional positioning

Sources:
  Nifty OI:  GET https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY
  Stock OI:  GET https://www.nseindia.com/api/option-chain-equities?symbol={TICKER}

Both are NSE public endpoints. No authentication required.
Available only during market hours on trading days.

Output:
  MarketPCR dataclass     — Nifty-level PCR + sentiment label
  StockOIData dataclass   — per-stock call/put OI, net bias, unusual activity flag
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_NSE_HOME          = "https://www.nseindia.com"
_NIFTY_OC_URL      = "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY"
_STOCK_OC_URL      = "https://www.nseindia.com/api/option-chain-equities?symbol={symbol}"
_TIMEOUT           = 15

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/option-chain",
    "Connection":      "keep-alive",
}

# PCR interpretation thresholds
_PCR_BULLISH_THRESHOLD  = 1.2   # PCR > 1.2 → more puts → contrarian bullish
_PCR_BEARISH_THRESHOLD  = 0.8   # PCR < 0.8 → more calls → contrarian bearish

# Unusual OI threshold — flag if single strike OI > X% of total OI
_UNUSUAL_OI_PCT_THRESHOLD = 0.20


@dataclass
class MarketPCR:
    """Nifty-level Put-Call Ratio and derived market sentiment."""
    pcr:             Optional[float]   # total put OI / total call OI
    total_call_oi:   int = 0
    total_put_oi:    int = 0
    sentiment:       str = "neutral"   # "bullish", "bearish", "neutral"
    max_pain:        Optional[float] = None  # strike with max OI pain
    data_available:  bool = False


@dataclass
class StrikeOI:
    """OI data for a single strike price."""
    strike:   float
    call_oi:  int
    put_oi:   int
    call_chg: int    # change in call OI
    put_chg:  int    # change in put OI


@dataclass
class StockOIData:
    ticker:              str
    pcr:                 Optional[float] = None   # ADD default
    total_call_oi:       int   = 0
    total_put_oi:        int   = 0
    net_oi_bias:         str   = "neutral"
    unusual_call_strike: Optional[float] = None
    unusual_put_strike:  Optional[float] = None
    top_strikes:         list  = field(default_factory=list)
    data_available:      bool  = False


def _safe_int(val) -> int:
    try:
        return int(float(str(val).replace(",", "").strip()))
    except (ValueError, TypeError):
        return 0


def _safe_float(val) -> Optional[float]:
    try:
        f = float(str(val).replace(",", "").strip())
        return None if f != f else f  # NaN check
    except (ValueError, TypeError):
        return None


def _derive_pcr_sentiment(pcr: Optional[float]) -> str:
    if pcr is None:
        return "neutral"
    if pcr > _PCR_BULLISH_THRESHOLD:
        return "bullish"   # heavy put buying = hedging = contrarian bullish
    elif pcr < _PCR_BEARISH_THRESHOLD:
        return "bearish"   # heavy call buying = speculation = contrarian bearish
    return "neutral"


def _derive_oi_bias(call_oi: int, put_oi: int, pcr: Optional[float]) -> str:
    """
    Classify stock OI buildup direction.
    call_buildup = calls rising faster = bearish (resistance being written)
    put_buildup  = puts rising faster  = bullish (support being written)
    """
    if call_oi == 0 and put_oi == 0:
        return "neutral"
    if pcr is not None:
        if pcr > _PCR_BULLISH_THRESHOLD:
            return "put_buildup"
        elif pcr < _PCR_BEARISH_THRESHOLD:
            return "call_buildup"
    return "neutral"


def _parse_option_chain(records: list) -> tuple:
    """
    Parse NSE option chain records list.
    Returns (total_call_oi, total_put_oi, strikes: list[StrikeOI])

    NSE option chain record structure per strike:
    {
      "strikePrice": 24000,
      "CE": {"openInterest": 12345, "changeinOpenInterest": 234, ...},
      "PE": {"openInterest": 23456, "changeinOpenInterest": -123, ...}
    }
    """
    total_call_oi = 0
    total_put_oi  = 0
    strikes       = []

    for record in records:
        strike = _safe_float(record.get("strikePrice", 0)) or 0.0
        ce = record.get("CE", {}) or {}
        pe = record.get("PE", {}) or {}

        call_oi  = _safe_int(ce.get("openInterest", 0))
        put_oi   = _safe_int(pe.get("openInterest", 0))
        call_chg = _safe_int(ce.get("changeinOpenInterest", 0))
        put_chg  = _safe_int(pe.get("changeinOpenInterest", 0))

        total_call_oi += call_oi
        total_put_oi  += put_oi

        if call_oi > 0 or put_oi > 0:
            strikes.append(StrikeOI(
                strike=strike,
                call_oi=call_oi,
                put_oi=put_oi,
                call_chg=call_chg,
                put_chg=put_chg
            ))

    return total_call_oi, total_put_oi, strikes


def _find_unusual_strikes(
    strikes: list,
    total_call_oi: int,
    total_put_oi: int
) -> tuple:
    """
    Find strikes with unusually high OI concentration.
    Returns (unusual_call_strike, unusual_put_strike)
    """
    unusual_call = None
    unusual_put  = None

    for s in strikes:
        if total_call_oi > 0:
            if s.call_oi / total_call_oi > _UNUSUAL_OI_PCT_THRESHOLD:
                if unusual_call is None or s.call_oi > strikes[0].call_oi:
                    unusual_call = s.strike
        if total_put_oi > 0:
            if s.put_oi / total_put_oi > _UNUSUAL_OI_PCT_THRESHOLD:
                if unusual_put is None or s.put_oi > strikes[0].put_oi:
                    unusual_put = s.strike

    return unusual_call, unusual_put


def _find_max_pain(strikes: list) -> Optional[float]:
    """
    Max pain = strike where total OI value loss for option buyers is maximized.
    Simplified: strike with highest combined call + put OI.
    """
    if not strikes:
        return None
    return max(strikes, key=lambda s: s.call_oi + s.put_oi).strike


async def _fetch_option_chain(url: str, client: httpx.AsyncClient) -> Optional[list]:
    """Fetch and extract records from NSE option chain endpoint."""
    try:
        response = await client.get(url, headers=_NSE_HEADERS)
        if response.status_code != 200:
            logger.debug("OC endpoint HTTP %d: %s", response.status_code, url)
            return None
        data = response.json()
        # NSE wraps in {"records": {"data": [...]}}
        records = (
            data.get("records", {}).get("data", []) or
            data.get("data", [])
        )
        return records if isinstance(records, list) else None
    except Exception as e:
        logger.debug("Option chain fetch failed for %s: %s", url, e)
        return None


async def fetch_market_pcr() -> MarketPCR:
    """
    Fetch Nifty-level PCR from NSE option chain.
    Called once per cycle — shared across all tickers in MacroAgent.

    Returns MarketPCR with data_available=False on any failure.
    Never raises.
    """
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT,
            follow_redirects=True
        ) as client:
            await client.get(_NSE_HOME, headers=_NSE_HEADERS)
            records = await _fetch_option_chain(_NIFTY_OC_URL, client)

            if not records:
                return MarketPCR(pcr=None, data_available=False)

            total_call_oi, total_put_oi, strikes = _parse_option_chain(records)

            if total_call_oi == 0:
                return MarketPCR(pcr=None, data_available=False)

            pcr       = round(total_put_oi / total_call_oi, 4)
            sentiment = _derive_pcr_sentiment(pcr)
            max_pain  = _find_max_pain(strikes)

            logger.info(
                "Nifty PCR: %.4f sentiment=%s call_oi=%d put_oi=%d max_pain=%s",
                pcr, sentiment, total_call_oi, total_put_oi, max_pain
            )

            return MarketPCR(
                pcr=pcr,
                total_call_oi=total_call_oi,
                total_put_oi=total_put_oi,
                sentiment=sentiment,
                max_pain=max_pain,
                data_available=True
            )

    except Exception as e:
        logger.debug("fetch_market_pcr: unavailable: %s", e)
        return MarketPCR(pcr=None, data_available=False)


async def fetch_stock_oi(ticker: str) -> StockOIData:
    """
    Fetch per-stock options OI from NSE equity option chain.
    Called per ticker — wired into TechnicalAgent.

    Returns StockOIData with data_available=False on any failure.
    Never raises.
    """
    ticker = ticker.upper()
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT,
            follow_redirects=True
        ) as client:
            await client.get(_NSE_HOME, headers=_NSE_HEADERS)
            url     = _STOCK_OC_URL.format(symbol=ticker)
            records = await _fetch_option_chain(url, client)

            if not records:
                logger.debug("Stock OI: no option chain data for %s", ticker)
                return StockOIData(ticker=ticker, data_available=False)

            total_call_oi, total_put_oi, strikes = _parse_option_chain(records)

            if total_call_oi == 0 and total_put_oi == 0:
                return StockOIData(ticker=ticker, data_available=False)

            pcr = round(total_put_oi / total_call_oi, 4) if total_call_oi > 0 else None
            bias = _derive_oi_bias(total_call_oi, total_put_oi, pcr)

            unusual_call, unusual_put = _find_unusual_strikes(
                strikes, total_call_oi, total_put_oi
            )

            # Top 5 strikes by combined OI
            top_strikes = sorted(
                strikes,
                key=lambda s: s.call_oi + s.put_oi,
                reverse=True
            )[:5]

            logger.info(
                "Stock OI: %s pcr=%s bias=%s call_oi=%d put_oi=%d",
                ticker, pcr, bias, total_call_oi, total_put_oi
            )

            return StockOIData(
                ticker=ticker,
                pcr=pcr,
                total_call_oi=total_call_oi,
                total_put_oi=total_put_oi,
                net_oi_bias=bias,
                unusual_call_strike=unusual_call,
                unusual_put_strike=unusual_put,
                top_strikes=top_strikes,
                data_available=True
            )

    except Exception as e:
        logger.debug("fetch_stock_oi: unavailable for %s: %s", ticker, e)
        return StockOIData(ticker=ticker, data_available=False)