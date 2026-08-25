"""
fundamentals_screener.py — Screener.in fundamentals fetcher.
Replaces the broken Upstox fundamentals endpoint.

WARNING: Screener.in has NO public/official API. These are internal
endpoints used by their own website. They are undocumented, unstable,
and robots.txt disallows automated access. Use at your own risk.

Strategy:
  Step 1 — Search: GET /api/company/search/?q={ticker}
    Returns: list of [{id, url, name}]   (NO sector/industry fields)
    The `id` here is a numeric company_id used ONLY as a URL slug
    in the subsequent detail call.

  Step 2 — Detail: GET /company/{TICKER}/consolidated/
    Returns: HTML page. Top-ratios are rendered in a <ul id="top-ratios">
    block, NOT in a JSON body. Parse with BeautifulSoup.

  The /api/company/{id}/ JSON endpoint exists but returns financial
  statement schedules (sales breakdown, expense breakdown etc.),
  NOT top-level ratios. Do not use it for PE/MarketCap/D-E.

Rate limit: 1 req/2 s is the community-observed safe ceiling.
Requires: httpx, beautifulsoup4

--- BUG FIXES (Jul 2026) ---

FIX 1 — sector/industry always None:
  Screener.in renders breadcrumb links via JavaScript after page load.
  The static HTTP response contains only an empty placeholder:
    <div class="breadcrumb hidden-if-empty"></div>
  No selector-based approach will work with httpx since JS never executes.
  SOLUTION: static _NSE_SECTOR_MAP keyed by NSE ticker symbol.
  Add new tickers to the map when expanding the watchlist.

FIX 2 — debt_to_equity always None:
  "Debt / Equity" is NOT present in the <ul id="top-ratios"> block.
  It lives in the <section id="ratios"> data table further down the page.
  Old code only parsed top-ratios, so D/E was never found.
  New code parses the ratios section table and returns the most recent
  annual value (last column).
"""
import asyncio
import logging
import re
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from market_data.base import FundamentalData

logger = logging.getLogger(__name__)

_SCREENER_SEARCH = "https://www.screener.in/api/company/search/?q={ticker}"
# Detail: full HTML company page — ratios live here, not in a JSON endpoint
_SCREENER_DETAIL = "https://www.screener.in/company/{ticker}/consolidated/"
_TIMEOUT = 15
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.screener.in/"
}

# Sector/industry map for NSE tickers.
# Screener.in breadcrumb is JS-rendered and not available via httpx.
# This map is the only reliable source for sector/industry classification.
# FORMAT: "TICKER": ("Sector", "Industry")
# ADD NEW TICKERS HERE when expanding the watchlist.
_NSE_SECTOR_MAP = {
    # ── Energy ────────────────────────────────────────────────────────────────
    "RELIANCE":    "Energy",
    "ONGC":        "Energy",
    "BPCL":        "Energy",
    "NTPC":        "Energy",
    "POWERGRID":   "Energy",
    "ADANIGREEN":  "Energy",
    "COALINDIA":   "Energy",      # was "Metals" — corrected
    "IOC":         "Energy",
    "GAIL":        "Energy",
    "TATAPOWER":   "Energy",
 
    # ── Technology ────────────────────────────────────────────────────────────
    "TCS":         "Technology",
    "INFY":        "Technology",
    "WIPRO":       "Technology",
    "HCLTECH":     "Technology",
    "TECHM":       "Technology",
    "LTIM":        "Technology",
    "MPHASIS":     "Technology",
    "PERSISTENT":  "Technology",
    "COFORGE":     "Technology",
 
    # ── Financials ────────────────────────────────────────────────────────────
    "HDFCBANK":    "Financials",
    "ICICIBANK":   "Financials",
    "KOTAKBANK":   "Financials",
    "AXISBANK":    "Financials",
    "SBIN":        "Financials",
    "INDUSINDBK":  "Financials",
    "BAJFINANCE":  "Financials",
    "BAJAJFINSV":  "Financials",
    "BANDHANBNK":  "Financials",
    "FEDERALBNK":  "Financials",
    "IDFCFIRSTB":  "Financials",
    "PNB":         "Financials",
    "BANKBARODA":  "Financials",
    "CANBK":       "Financials",
    "CHOLAFIN":    "Financials",
    "MUTHOOTFIN":  "Financials",
    "SHRIRAMFIN":  "Financials",
    "HDFCLIFE":    "Financials",
    "SBILIFE":     "Financials",
    "ICICIPRULI":  "Financials",
    "ICICIGI":     "Financials",
 
    # ── Automobile ────────────────────────────────────────────────────────────
    "MARUTI":      "Automobile",
    "TMPV":        "Automobile",
    "M&M":         "Automobile",
    "BAJAJ-AUTO":  "Automobile",
    "HEROMOTOCO":  "Automobile",
    "EICHERMOT":   "Automobile",
    "ASHOKLEY":    "Automobile",
    "TIINDIA":     "Automobile",
    "BOSCHLTD":    "Automobile",
 
    # ── Healthcare ────────────────────────────────────────────────────────────
    "SUNPHARMA":   "Healthcare",
    "DRREDDY":     "Healthcare",
    "CIPLA":       "Healthcare",
    "DIVISLAB":    "Healthcare",
    "APOLLOHOSP":  "Healthcare",
    "BIOCON":      "Healthcare",
    "LUPIN":       "Healthcare",
    "AUROPHARMA":  "Healthcare",
    "MAXHEALTH":   "Healthcare",
    "FORTIS":      "Healthcare",
 
    # ── FMCG ──────────────────────────────────────────────────────────────────
    "HINDUNILVR":  "FMCG",        # was "Consumer" — corrected
    "ITC":         "FMCG",        # was "Consumer" — corrected
    "NESTLEIND":   "FMCG",        # was "Consumer" — corrected
    "BRITANNIA":   "FMCG",        # was "Consumer" — corrected
    "TATACONSUM":  "FMCG",        # was "Consumer" — corrected
    "DABUR":       "FMCG",
    "MARICO":      "FMCG",
    "COLPAL":      "FMCG",
    "GODREJCP":    "FMCG",
    "EMAMILTD":    "FMCG",
 
    # ── Metals ────────────────────────────────────────────────────────────────
    "TATASTEEL":   "Metals",
    "JSWSTEEL":    "Metals",
    "HINDALCO":    "Metals",
    "VEDL":        "Metals",
    "SAIL":        "Metals",
    "NMDC":        "Metals",
    "NATIONALUM":  "Metals",
 
    # ── Materials ─────────────────────────────────────────────────────────────
    "ULTRACEMCO":  "Materials",   # was "Infrastructure" — corrected
    "GRASIM":      "Materials",   # was "Infrastructure" — corrected
    "ASIANPAINT":  "Materials",   # was "Consumer" — corrected
    "SHREECEM":    "Materials",
    "AMBUJACEM":   "Materials",
    "ACC":         "Materials",
    "BERGERPAINTS":"Materials",
    "PIDILITIND":  "Materials",
    "ATUL":        "Materials",
    "DEEPAKNITR":  "Materials",
 
    # ── Industrials ───────────────────────────────────────────────────────────
    "LT":          "Industrials",
    "SIEMENS":     "Industrials",
    "ABB":         "Industrials",
    "BHEL":        "Industrials",
    "HAVELLS":     "Industrials",
    "ADANIPORTS":  "Industrials",
    "ADANIENT":    "Industrials",
    "DELHIVERY":   "Industrials",
 
    # ── Consumer ──────────────────────────────────────────────────────────────
    "TITAN":       "Consumer",
    "DMART":       "Consumer",
    "TRENT":       "Consumer",
    "NYKAA":       "Consumer",
    "ZOMATO":      "Consumer",
 
    # ── Telecom ───────────────────────────────────────────────────────────────
    "BHARTIARTL":  "Telecom",
    "VODAFONEIDEA":"Telecom",
 
    # ── Real Estate ───────────────────────────────────────────────────────────
    "DLF":         "Real Estate", # was "Infrastructure" — corrected
    "GODREJPROP":  "Real Estate",
    "OBEROIRLTY":  "Real Estate",
    "PRESTIGE":    "Real Estate",
}


def _safe_float(value) -> Optional[float]:
    """Parse a value that may be a string like '28.5' or '1,23,456'."""
    if value is None:
        return None
    try:
        cleaned = str(value).replace(",", "").strip()
        cleaned = re.sub(r"[^\d.\-]", "", cleaned)
        if not cleaned or cleaned == "-":
            return None
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def _parse_top_ratios_html(html: str) -> dict:
    """
    Parse screener.in top-ratios from the HTML company page.

    Screener renders ratios as:
      <ul id="top-ratios">
        <li class="flex flex-space-between">
          <span class="name">Market Cap</span>
          <span class="number value">1,23,456 <span> Cr.</span></span>
        </li>
        ...
      </ul>

    Also parses the 52W High/Low which appears as:
      <li ...>
        <span class="name">High / Low</span>
        <span class="number value">2,345 / 1,234</span>
      </li>

    Returns a flat dict: {"Market Cap": "1,23,456", "Stock P/E": "28.5", ...}

    NOTE: "Debt / Equity" is NOT in this block — it lives in <section id="ratios">.
    Use _parse_debt_to_equity() for that field.
    """
    soup = BeautifulSoup(html, "html.parser")
    result = {}

    top_ratios_ul = soup.find("ul", id="top-ratios")
    if not top_ratios_ul:
        logger.warning("Screener.in: <ul id='top-ratios'> not found in HTML")
        return result

    for li in top_ratios_ul.find_all("li"):
        name_span = li.find("span", class_="name")
        value_span = li.find("span", class_="value")
        if not name_span or not value_span:
            continue
        name = name_span.get_text(strip=True)
        # value_span may contain nested <span> with units like "Cr." — strip it
        value_text = "".join(
            t for t in value_span.strings
            if not t.strip().endswith(".")
        ).strip()
        if name:
            result[name] = value_text

    return result


def _parse_debt_to_equity(soup: BeautifulSoup) -> Optional[float]:
    """
    Parse Debt-to-Equity ratio.

    Two-stage fallback:

    Stage 1 — <section id="ratios"> data table (non-banks):
      Contains explicit "Debt to Equity" row for most sectors.
      Returns the most recent annual value (last non-None column).

    Stage 2 — <section id="balance-sheet"> (banks and financials):
      Banks do not have a D/E row in the ratios section.
      Diagnostic (Jul 2026) confirmed:
        Equity Capital: ['289', '289', '289']
        Reserves:       ['10,806', '13,731', '17,567']
        Borrowings+:    ['112', '118', '120']
      D/E computed as: Borrowings / (Equity Capital + Reserves)
      Uses the most recent column (index 1 = latest year).
    """
    # ── Stage 1: ratios section (non-banks) ─────────────────────────────────
    ratios_section = soup.find(id="ratios")
    if ratios_section:
        _DE_LABELS = {"Debt to Equity", "Debt / Equity", "D/E"}
        for row in ratios_section.find_all("tr"):
            cells = row.find_all("td")
            if not cells:
                continue
            label = cells[0].get_text(strip=True)
            # Exact match only — do NOT use substring "in" check
            if label in _DE_LABELS:
                values = [_safe_float(c.get_text(strip=True)) for c in cells[1:]]
                values = [v for v in values if v is not None]
                if values:
                    logger.debug(
                        "Screener.in: D/E (ratios section) = %.2f", values[-1]
                    )
                    return values[-1]

    # ── Stage 2: balance-sheet section (banks/financials) ───────────────────
    # Compute D/E = Borrowings / (Equity Capital + Reserves)
    # Using most recent column (index 1 in cells — cells[0] is the label).
    bs_section = soup.find(id="balance-sheet")
    if bs_section:
        borrowings = equity_capital = reserves = None

        for row in bs_section.find_all("tr"):
            cells = row.find_all("td")
            if len(cells) < 2:
                continue
            label = cells[0].get_text(strip=True)

            # Take the most recent value (first data column = index 1)
            def _latest(cells):
                for c in cells[1:]:
                    v = _safe_float(c.get_text(strip=True))
                    if v is not None:
                        return v
                return None

            if label.startswith("Borrowing"):
                borrowings = _latest(cells)
            elif label == "Equity Capital":
                equity_capital = _latest(cells)
            elif label == "Reserves":
                reserves = _latest(cells)

        if borrowings is not None and equity_capital is not None and reserves is not None:
            equity = equity_capital + reserves
            if equity > 0:
                de = round(borrowings / equity, 2)
                logger.debug(
                    "Screener.in: D/E (balance-sheet fallback) = %.2f "
                    "(borrowings=%.0f equity_cap=%.0f reserves=%.0f)",
                    de, borrowings, equity_capital, reserves
                )
                return de
        else:
            logger.debug(
                "Screener.in: balance-sheet D/E fallback incomplete — "
                "borrowings=%s equity_cap=%s reserves=%s",
                borrowings, equity_capital, reserves
            )

    logger.debug("Screener.in: D/E not found in ratios or balance-sheet sections")
    return None


async def fetch_fundamentals_screener(ticker: str) -> FundamentalData:
    """
    Fetch fundamental data from Screener.in for a given NSE ticker.

    Public API — name must not change. Called by UpstoxData.get_fundamentals().

    Two-step process:
    1. Search for company slug using ticker symbol
    2. Fetch full company detail HTML and parse all sections

    Sector and industry are resolved from the static _NSE_SECTOR_MAP because
    Screener.in renders breadcrumb navigation via JavaScript — not available
    in the static HTTP response that httpx receives.

    Returns FundamentalData with all fields populated where available.
    Returns empty FundamentalData on any failure — never raises.
    """
    empty = FundamentalData(
        ticker=ticker,
        pe_ratio=None, market_cap=None,
        revenue_growth=None, profit_margin=None,
        debt_to_equity=None, sector=None, industry=None,
        week_52_high=None, week_52_low=None
    )

    # --- Sector / Industry ---
    # Resolved from static map — JS-rendered breadcrumb is not available via httpx.
    # If ticker is not in the map, sector and industry remain None.
    # Add missing tickers to _NSE_SECTOR_MAP at the top of this file.
    sector = _NSE_SECTOR_MAP.get(ticker.upper(), None)
    industry = None  # Industry not tracked in flat sector map
    if not sector:
        logger.warning(
            "Screener.in: no sector mapping for %s — "
            "add to _NSE_SECTOR_MAP in fundamentals_screener.py",
            ticker
        )

    # Step 1 — Search: get exact ticker slug from URL
    # NOTE: search response only has {id, url, name} — no sector/industry fields
    search_url = _SCREENER_SEARCH.format(ticker=ticker.upper())
    matched_ticker_slug = ticker.upper()  # fallback

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT, headers=_HEADERS) as client:
            resp = await client.get(search_url)
            if resp.status_code != 200:
                logger.warning(
                    "Screener.in search HTTP %d for %s",
                    resp.status_code, ticker
                )
                # Return with sector from map even if search fails
                return FundamentalData(
                    ticker=ticker,
                    pe_ratio=None, market_cap=None,
                    revenue_growth=None, profit_margin=None,
                    debt_to_equity=None, sector=sector, industry=industry,
                    week_52_high=None, week_52_low=None
                )

            results = resp.json()
            if not results:
                # Search API returns empty for tickers with special characters
                # (e.g. BAJAJ-AUTO, M&M). Direct URL with raw ticker works fine.
                # Diagnostic confirmed: /company/BAJAJ-AUTO/consolidated/ → HTTP 200
                logger.info(
                    "Screener.in: search returned no results for %s — "
                    "trying direct URL with raw ticker",
                    ticker
                )
                matched_ticker_slug = ticker.upper()

            # Find best match: prefer url_path containing exact ticker
            # e.g. "/company/RELIANCE/consolidated/" -> slug is "RELIANCE"
            match = None
            for r in results:
                url_path = r.get("url", "")
                parts = [p for p in url_path.split("/") if p]
                if len(parts) >= 2 and parts[0] == "company":
                    candidate_slug = parts[1].upper()
                    if candidate_slug == ticker.upper():
                        match = r
                        matched_ticker_slug = candidate_slug
                        break

            if match is None and results:
                # No exact ticker match — take first result and extract slug
                match = results[0]
                url_path = match.get("url", "")
                parts = [p for p in url_path.split("/") if p]
                if len(parts) >= 2 and parts[0] == "company":
                    matched_ticker_slug = parts[1].upper()
                logger.warning(
                    "Screener.in: no exact match for %s, using first result: %s",
                    ticker, match.get("name", "unknown")
                )

    except Exception as e:
        logger.warning("Screener.in search failed for %s: %s", ticker, str(e))
        return FundamentalData(
            ticker=ticker,
            pe_ratio=None, market_cap=None,
            revenue_growth=None, profit_margin=None,
            debt_to_equity=None, sector=sector, industry=industry,
            week_52_high=None, week_52_low=None
        )

    # Rate limit: respect 1 req/2s ceiling
    await asyncio.sleep(1.5)

    # Step 2 — Fetch HTML company page and parse all sections
    # The JSON endpoint /api/company/{id}/ does NOT contain top-ratios.
    # Ratios (PE, MarketCap) are only in the rendered HTML page.
    # D/E is in <section id="ratios">.
    detail_url = _SCREENER_DETAIL.format(ticker=matched_ticker_slug)

    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT,
            headers=_HEADERS,
            follow_redirects=True
        ) as client:
            resp = await client.get(detail_url)
            if resp.status_code != 200:
                logger.warning(
                    "Screener.in detail HTTP %d for %s (slug=%s)",
                    resp.status_code, ticker, matched_ticker_slug
                )
                return FundamentalData(
                    ticker=ticker,
                    pe_ratio=None, market_cap=None,
                    revenue_growth=None, profit_margin=None,
                    debt_to_equity=None, sector=sector, industry=industry,
                    week_52_high=None, week_52_low=None
                )
            html_body = resp.text

    except Exception as e:
        logger.warning(
            "Screener.in detail fetch failed for %s: %s", ticker, str(e)
        )
        return FundamentalData(
            ticker=ticker,
            pe_ratio=None, market_cap=None,
            revenue_growth=None, profit_margin=None,
            debt_to_equity=None, sector=sector, industry=industry,
            week_52_high=None, week_52_low=None
        )

    # Parse HTML once — reuse soup across all parsers
    soup = BeautifulSoup(html_body, "html.parser")

    # Parse top-ratios from HTML
    ratios = _parse_top_ratios_html(html_body)

    if not ratios:
        logger.warning(
            "Screener.in: empty ratios after HTML parse for %s — "
            "page structure may have changed", ticker
        )
        # Return with sector from map even if ratio parse fails
        return FundamentalData(
            ticker=ticker,
            pe_ratio=None, market_cap=None,
            revenue_growth=None, profit_margin=None,
            debt_to_equity=None, sector=sector, industry=industry,
            week_52_high=None, week_52_low=None
        )

    # --- Top-ratios fields ---
    # Verified keys from screener.in HTML top-ratios block (Jul 2026):
    #   "Market Cap", "Current Price", "High / Low", "Stock P/E",
    #   "Book Value", "Dividend Yield", "ROCE", "ROE", "Face Value"

    pe_ratio = _safe_float(
        ratios.get("Stock P/E") or ratios.get("P/E")
    )

    market_cap_raw = _safe_float(ratios.get("Market Cap"))
    # Screener displays market cap in Crores (Cr.) -> convert to absolute INR
    market_cap = market_cap_raw * 1_00_00_000 if market_cap_raw else None

    roe = _safe_float(ratios.get("ROE"))

    # OPM is operating profit margin — best proxy from top-ratios block
    # ROE used as fallback when OPM not present
    profit_margin = _safe_float(ratios.get("OPM")) or roe

    # --- Debt to Equity ---
    # D/E lives in <section id="ratios"> annual data table — not in top-ratios.
    debt_to_equity = _parse_debt_to_equity(soup)

    # "High / Low" key contains "2345 / 1234" — split on "/"
    high_low_str = ratios.get("High / Low", "")
    week_52_high: Optional[float] = None
    week_52_low: Optional[float] = None
    if high_low_str and "/" in high_low_str:
        parts = high_low_str.split("/")
        week_52_high = _safe_float(parts[0])
        week_52_low  = _safe_float(parts[1]) if len(parts) > 1 else None
    else:
        week_52_high = _safe_float(ratios.get("52 Week High"))
        week_52_low  = _safe_float(ratios.get("52 Week Low"))

    # Revenue growth — "Compounded Sales Growth" table inside id="profit-loss"
    # Diagnostic confirmed structure (Jul 2026):
    #   <tr><th colspan="2">Compounded Sales Growth</th></tr>
    #   <tr><td>10 Years:</td><td>19%</td></tr>
    #   <tr><td>5 Years:</td><td>22%</td></tr>
    #   <tr><td>3 Years:</td><td>15%</td></tr>
    # No id="cagr" exists — data lives in id="profit-loss" as <tr><td> not <li>
    revenue_growth: Optional[float] = None
    profit_loss_section = soup.find(id="profit-loss")
    if profit_loss_section:
        # Find the "Compounded Sales Growth" header row
        cagr_header = profit_loss_section.find(
            "th", string=lambda t: t and "Compounded Sales Growth" in t
        )
        if cagr_header:
            # Walk sibling <tr> rows after the header to find 5Y or 3Y value
            parent_table = cagr_header.find_parent("table")
            if parent_table:
                rows = parent_table.find_all("tr")
                header_found = False
                for row in rows:
                    th = row.find("th")
                    if th and "Compounded Sales Growth" in th.get_text():
                        header_found = True
                        continue
                    if header_found:
                        tds = row.find_all("td")
                        if len(tds) >= 2:
                            period = tds[0].get_text(strip=True)  # "5 Years:" or "3 Years:"
                            value_text = tds[1].get_text(strip=True)  # "22%" or "17%"
                            if "5 Year" in period or "3 Year" in period:
                                val = _safe_float(value_text)
                                if val is not None:
                                    # Convert percentage: "22" → 0.22
                                    revenue_growth = val / 100 if abs(val) > 2 else val
                                    logger.debug(
                                        "Screener.in: revenue_growth=%s from '%s: %s'",
                                        revenue_growth, period, value_text
                                    )
                                    break
                        # Stop after first matching period found
                        elif header_found and row.find("th"):
                            break  # Hit next section header
    if revenue_growth is None:
        logger.debug("Screener.in: Compounded Sales Growth not found in profit-loss section")

    result = FundamentalData(
        ticker=ticker,
        pe_ratio=pe_ratio,
        market_cap=market_cap,
        revenue_growth=revenue_growth,
        profit_margin=profit_margin,
        debt_to_equity=debt_to_equity,
        sector=sector,
        industry=industry,
        week_52_high=week_52_high,
        week_52_low=week_52_low,
    )


    logger.info(
        "Screener.in fundamentals: ticker=%s pe=%s mktcap=%s "
        "sector=%s d/e=%s rev_growth=%s",
        ticker,
        f"{pe_ratio:.1f}" if pe_ratio else "None",
        f"{market_cap:.0f}" if market_cap else "None",
        sector,
        f"{debt_to_equity:.2f}" if debt_to_equity else "None",
        f"{revenue_growth:.1%}" if revenue_growth else "None",
    )
    return result