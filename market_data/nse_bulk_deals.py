"""
market_data/nse_bulk_deals.py — NSE Bulk and Block Deal Fetcher

Fetches today's bulk and block deals from NSE public endpoints.
No authentication required.

Sources:
  Bulk deals: GET https://www.nseindia.com/api/bulk-deals
  Block deals: GET https://www.nseindia.com/api/block-deals

Both return lists of deal records for the current trading day.
Available intraday — updates throughout the session.

Output (BulkDealSummary dataclass):
  ticker          — NSE symbol
  bulk_deals      — list of BulkDeal (qty, price, client_type, buy_sell)
  block_deals     — list of BlockDeal
  net_buy_qty     — net institutional buy quantity (buy - sell)
  signal          — derived: "institutional_buying", "institutional_selling",
                    "mixed", "no_activity"
  total_deal_value_cr — approximate deal value in crore
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_BULK_DEAL_URL  = "https://www.nseindia.com/api/snapshot-capital-market-largedeal?bandtype=bulk_deals&view=mode"
_BLOCK_DEAL_URL = "https://www.nseindia.com/api/snapshot-capital-market-largedeal?bandtype=block_deals&view=mode"
_NSE_HOME       = "https://www.nseindia.com"
_TIMEOUT        = 15

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/market-data/bulk-block-deals",
    "Connection":      "keep-alive",
}

# Minimum deal value in crore to count as significant
_MIN_DEAL_VALUE_CR = 1.0


@dataclass
class BulkDeal:
    symbol:      str
    client_name: str
    buy_sell:    str            # "BUY" or "SELL"
    qty:         int
    price:       float
    deal_value_cr: float        # qty * price / 1e7


@dataclass
class BlockDeal:
    symbol:      str
    client_name: str
    buy_sell:    str
    qty:         int
    price:       float
    deal_value_cr: float


@dataclass
class BulkDealSummary:
    ticker:              str
    bulk_deals:          list = field(default_factory=list)   # list[BulkDeal]
    block_deals:         list = field(default_factory=list)   # list[BlockDeal]
    net_buy_qty:         int  = 0
    total_deal_value_cr: float = 0.0
    signal:              str  = "no_activity"
    data_available:      bool = False


def _parse_float(val) -> float:
    try:
        return float(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return 0.0


def _parse_int(val) -> int:
    try:
        return int(float(str(val).replace(",", "").strip()))
    except (ValueError, TypeError):
        return 0


def _derive_signal(net_buy_qty: int, total_value_cr: float) -> str:
    """
    Classify bulk/block deal activity into a signal label.
    Threshold: net qty direction + minimum deal value.
    """
    if total_value_cr < _MIN_DEAL_VALUE_CR:
        return "no_activity"
    if net_buy_qty > 0:
        return "institutional_buying"
    elif net_buy_qty < 0:
        return "institutional_selling"
    else:
        return "mixed"


def _parse_bulk_deals(data: list, ticker: str) -> list:
    """Parse NSE bulk deals response, filter to ticker."""
    deals = []
    if not data or not isinstance(data, list):
        return deals
    for item in data:
        symbol = (item.get("symbol") or item.get("Symbol") or "").strip().upper()
        if symbol != ticker.upper():
            continue
        try:
            qty   = _parse_int(item.get("qty") or item.get("Quantity_Traded") or 0)
            price = _parse_float(item.get("watp") or item.get("price") or item.get("Trade_Price") or 0)
            buy_sell = (
                item.get("buySell") or
                item.get("Buy_Sell") or ""
            ).strip().upper()
            client = (
                item.get("clientName") or
                item.get("Client_Name") or "Unknown"
            ).strip()
            value_cr = round(qty * price / 1e7, 2)
            deals.append(BulkDeal(
                symbol=symbol,
                client_name=client,
                buy_sell=buy_sell,
                qty=qty,
                price=price,
                deal_value_cr=value_cr
            ))
        except Exception as e:
            logger.debug("Bulk deal parse error for %s: %s", ticker, e)
    return deals


def _parse_block_deals(data: list, ticker: str) -> list:
    """Parse NSE block deals response, filter to ticker."""
    deals = []
    if not data or not isinstance(data, list):
        return deals
    for item in data:
        symbol = (item.get("symbol") or item.get("Symbol") or "").strip().upper()
        if symbol != ticker.upper():
            continue
        try:
            qty   = _parse_int(item.get("qty") or item.get("Quantity_Traded") or 0)
            price = _parse_float(item.get("watp") or item.get("price") or item.get("Trade_Price") or 0)
            buy_sell = (
                item.get("buySell") or
                item.get("Buy_Sell") or ""
            ).strip().upper()
            client = (
                item.get("clientName") or
                item.get("Client_Name") or "Unknown"
            ).strip()
            value_cr = round(qty * price / 1e7, 2)
            deals.append(BlockDeal(
                symbol=symbol,
                client_name=client,
                buy_sell=buy_sell,
                qty=qty,
                price=price,
                deal_value_cr=value_cr
            ))
        except Exception as e:
            logger.debug("Block deal parse error for %s: %s", ticker, e)
    return deals


def _build_summary(ticker: str, bulk: list, block: list) -> BulkDealSummary:
    """Combine bulk and block deals into a summary for one ticker."""
    all_deals = bulk + block
    if not all_deals:
        return BulkDealSummary(ticker=ticker, data_available=False)

    net_buy_qty = 0
    total_value = 0.0
    for d in all_deals:
        total_value += d.deal_value_cr
        if d.buy_sell == "BUY":
            net_buy_qty += d.qty
        elif d.buy_sell == "SELL":
            net_buy_qty -= d.qty

    signal = _derive_signal(net_buy_qty, total_value)

    return BulkDealSummary(
        ticker=ticker,
        bulk_deals=bulk,
        block_deals=block,
        net_buy_qty=net_buy_qty,
        total_deal_value_cr=round(total_value, 2),
        signal=signal,
        data_available=True
    )


async def fetch_bulk_deals(ticker: str) -> BulkDealSummary:
    """
    Fetch today's bulk and block deals for a single ticker from NSE.

    Returns BulkDealSummary with data_available=False if:
    - No deals found for this ticker today
    - Network error or NSE returned unexpected response

    Never raises — always returns BulkDealSummary.
    """
    ticker = ticker.upper()
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT,
            follow_redirects=True
        ) as client:
            # NSE requires session cookie
            await client.get(_NSE_HOME, headers=_NSE_HEADERS)

            # Fetch bulk and block deals concurrently
            import asyncio
            bulk_resp, block_resp = await asyncio.gather(
                client.get(_BULK_DEAL_URL,  headers=_NSE_HEADERS),
                client.get(_BLOCK_DEAL_URL, headers=_NSE_HEADERS),
                return_exceptions=True
            )

            bulk_data  = []
            block_data = []

            if not isinstance(bulk_resp, BaseException):
                if bulk_resp.status_code == 200:
                    raw = bulk_resp.json()
                    # NSE wraps in {"data": [...]} or returns list directly
                    bulk_data = raw.get("data", raw) if isinstance(raw, dict) else raw
                else:
                    logger.debug(
                        "NSE bulk deals HTTP %d for %s",
                        bulk_resp.status_code, ticker
                    )
            else:
                logger.debug("Bulk deal fetch failed for %s: %s", ticker, bulk_resp)

            if not isinstance(block_resp, BaseException):
                if block_resp.status_code == 200:
                    raw = bulk_resp.json()
                    bulk_data = raw.get("BULK_DEALS_DATA", raw.get("data", raw)) if isinstance(raw, dict) else raw
                else:
                    logger.debug(
                        "NSE block deals HTTP %d for %s",
                        block_resp.status_code, ticker
                    )
            else:
                logger.debug("Block deal fetch failed for %s: %s", ticker, block_resp)

            bulk  = _parse_bulk_deals(bulk_data,  ticker)
            block = _parse_block_deals(block_data, ticker)
            summary = _build_summary(ticker, bulk, block)

            if summary.data_available:
                logger.info(
                    "Bulk/block deals: %s signal=%s value=₹%.1fcr net_qty=%d",
                    ticker, summary.signal,
                    summary.total_deal_value_cr,
                    summary.net_buy_qty
                )
            else:
                logger.debug("Bulk/block deals: %s — no activity today", ticker)

            return summary

    except Exception as e:
        logger.warning("fetch_bulk_deals failed for %s: %s", ticker, str(e))
        return BulkDealSummary(ticker=ticker, data_available=False)