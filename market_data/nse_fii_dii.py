"""
market_data/nse_fii_dii.py — NSE FII/DII Daily Flow Fetcher

Fetches institutional flow data from NSE India public endpoints.
No authentication required. No API key. Pure HTTP.

Data source:
  NSE publishes daily FII/DII cash market activity as JSON:
  GET https://www.nseindia.com/api/fiidiiTradeReact

  Returns today's FII and DII net buy/sell values in cash segment.
  Available after ~18:30 IST on trading days.

Fallback:
  If today's data isn't available yet (pre-market or holiday),
  returns the most recent available day — never crashes the cycle.

Output (FIIDIIFlow dataclass):
  fii_net_crore   — FII net buy (+) or sell (-) in ₹ crore
  dii_net_crore   — DII net buy (+) or sell (-) in ₹ crore
  date            — Date the data corresponds to
  market_mood     — Derived: "institutional_buying", "institutional_selling",
                    "mixed_fii_buy_dii_sell", "mixed_fii_sell_dii_buy", "neutral"
  data_available  — False if NSE returned nothing (pre-market / holiday)
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_NSE_FII_DII_URL = "https://www.nseindia.com/api/fiidiiTradeReact"
_TIMEOUT = 15

# NSE requires browser-like headers — rejects bare httpx user-agent
_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/market-data/fii-dii-activity",
    "Connection": "keep-alive",
}


@dataclass
class FIIDIIFlow:
    fii_net_crore: Optional[float]   # Positive = net buy, Negative = net sell
    dii_net_crore: Optional[float]
    date: Optional[str]              # "DD-Mon-YYYY" as returned by NSE
    market_mood: str                 # Derived interpretation
    data_available: bool             # False if NSE returned no data


def _derive_mood(fii_net: Optional[float], dii_net: Optional[float]) -> str:
    """
    Classify institutional flow into a single market mood label.
    Threshold: ±500 crore to avoid noise on low-volume days.
    """
    if fii_net is None or dii_net is None:
        return "unknown"

    FII_THRESHOLD = 500.0
    DII_THRESHOLD = 500.0

    fii_buying = fii_net > FII_THRESHOLD
    fii_selling = fii_net < -FII_THRESHOLD
    dii_buying = dii_net > DII_THRESHOLD
    dii_selling = dii_net < -DII_THRESHOLD

    if fii_buying and dii_buying:
        return "institutional_buying"       # Both buying — strongest bullish signal
    elif fii_selling and dii_selling:
        return "institutional_selling"      # Both selling — strongest bearish signal
    elif fii_buying and dii_selling:
        return "mixed_fii_buy_dii_sell"     # FII accumulating, DII offloading
    elif fii_selling and dii_buying:
        return "mixed_fii_sell_dii_buy"     # DII supporting, FII exiting (common post-rally)
    else:
        return "neutral"                    # Neither crossed threshold


def _parse_response(data: list) -> FIIDIIFlow:
    """
    Parse NSE API response array.

    NSE returns a list of dicts, one per category. We need:
      category == "FII/FPI" for foreign institutional flow
      category == "DII"     for domestic institutional flow

    Each dict has: date, buyValue, sellValue, netValue (all as strings with commas).
    """
    if not data or not isinstance(data, list):
        return FIIDIIFlow(
            fii_net_crore=None,
            dii_net_crore=None,
            date=None,
            market_mood="unknown",
            data_available=False
        )

    fii_net = None
    dii_net = None
    flow_date = None

    for item in data:
        category = item.get("category", "").strip().upper()
        try:
            # NSE returns values like "12,345.67" — strip commas before parsing
            net_str = str(item.get("netValue", "0")).replace(",", "").strip()
            net_val = float(net_str)
        except (ValueError, TypeError):
            net_val = None

        if "FII" in category or "FPI" in category:
            fii_net = net_val
            flow_date = item.get("date")
        elif category == "DII":
            dii_net = net_val

    if fii_net is None and dii_net is None:
        return FIIDIIFlow(
            fii_net_crore=None,
            dii_net_crore=None,
            date=flow_date,
            market_mood="unknown",
            data_available=False
        )

    mood = _derive_mood(fii_net, dii_net)

    return FIIDIIFlow(
        fii_net_crore=round(fii_net, 2) if fii_net is not None else None,
        dii_net_crore=round(dii_net, 2) if dii_net is not None else None,
        date=flow_date,
        market_mood=mood,
        data_available=True
    )


async def fetch_fii_dii_flow() -> FIIDIIFlow:
    """
    Fetch today's FII/DII net flow from NSE.

    Returns FIIDIIFlow with data_available=False if:
    - NSE returns empty or malformed data (pre-market, holiday)
    - Network error

    Never raises — always returns a FIIDIIFlow object so the
    ingestion cycle never crashes on this optional data source.
    """
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
            # NSE requires a session cookie — hit the main page first
            await client.get(
                "https://www.nseindia.com",
                headers=_NSE_HEADERS
            )
            response = await client.get(
                _NSE_FII_DII_URL,
                headers=_NSE_HEADERS
            )

            if response.status_code != 200:
                logger.warning(
                    "NSE FII/DII API returned HTTP %d: %s",
                    response.status_code,
                    response.text[:200]
                )
                return FIIDIIFlow(
                    fii_net_crore=None,
                    dii_net_crore=None,
                    date=None,
                    market_mood="unknown",
                    data_available=False
                )

            data = response.json()
            result = _parse_response(data)

            if result.data_available:
                logger.info(
                    "FII/DII flow: date=%s FII=%.0f cr DII=%.0f cr mood=%s",
                    result.date,
                    result.fii_net_crore or 0,
                    result.dii_net_crore or 0,
                    result.market_mood
                )
            else:
                logger.info("FII/DII: no data available yet (pre-market or holiday)")

            return result

    except Exception as e:
        logger.warning("FII/DII fetch failed: %s", str(e))
        return FIIDIIFlow(
            fii_net_crore=None,
            dii_net_crore=None,
            date=None,
            market_mood="unknown",
            data_available=False
        )