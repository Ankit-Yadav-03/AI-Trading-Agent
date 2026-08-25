"""
scripts/test_screener_diagnostic.py
Run this on your local machine to diagnose D/E and revenue growth parsing.

Usage:
    python scripts/test_screener_diagnostic.py

Output tells you exactly:
- Which section IDs exist in the HTML
- Whether D/E and revenue growth sections are present or JS-rendered
- The exact HTML structure around debt and growth data
- Whether a source switch is needed or just selector fixes
"""
import asyncio
import re
import sys

import httpx
from bs4 import BeautifulSoup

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

TICKERS_TO_TEST = ["HDFCBANK", "ONGC", "BAJAJ-AUTO"]


async def diagnose_ticker(ticker: str):
    print(f"\n{'='*60}")
    print(f"DIAGNOSING: {ticker}")
    print(f"{'='*60}")

    # Step 1: Search
    search_url = f"https://www.screener.in/api/company/search/?q={ticker}"
    slug = ticker

    async with httpx.AsyncClient(timeout=_TIMEOUT, headers=_HEADERS) as client:
        resp = await client.get(search_url)
        print(f"\n[Search] HTTP {resp.status_code}")
        if resp.status_code != 200:
            print(f"  FAILED: {resp.text[:200]}")
            return
        results = resp.json()
        print(f"  Results: {results[:2]}")
        for r in results:
            url_path = r.get("url", "")
            parts = [p for p in url_path.split("/") if p]
            if len(parts) >= 2 and parts[0] == "company":
                if parts[1].upper() == ticker.upper():
                    slug = parts[1]
                    break
        print(f"  Slug resolved: {slug}")

    await asyncio.sleep(1.5)

    # Step 2: Detail page
    detail_url = f"https://www.screener.in/company/{slug}/consolidated/"
    print(f"\n[Detail] Fetching: {detail_url}")

    async with httpx.AsyncClient(timeout=_TIMEOUT, headers=_HEADERS, follow_redirects=True) as client:
        resp = await client.get(detail_url)
        print(f"  HTTP {resp.status_code} | {len(resp.text)} chars")
        if resp.status_code != 200:
            print(f"  FAILED")
            return
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")

    # 1. All section IDs
    print(f"\n[Sections] All <section> IDs found:")
    sections = soup.find_all("section")
    for s in sections:
        sid = s.get("id", "(no id)")
        print(f"  id='{sid}'")
    if not sections:
        print("  NONE FOUND — page may be heavily JS-rendered")

    # 2. All top-level div IDs (Screener sometimes uses divs not sections)
    print(f"\n[Divs with IDs] First 20:")
    divs = soup.find_all(id=True)
    for d in divs[:20]:
        print(f"  {d.name} id='{d.get('id')}'")

    # 3. top-ratios check
    print(f"\n[top-ratios] Checking <ul id='top-ratios'>:")
    top_ratios = soup.find("ul", id="top-ratios")
    if top_ratios:
        print("  FOUND — parsing fields:")
        for li in top_ratios.find_all("li"):
            name_span = li.find("span", class_="name")
            value_span = li.find("span", class_="value")
            if name_span and value_span:
                print(f"    {name_span.get_text(strip=True)}: {value_span.get_text(strip=True)}")
    else:
        print("  NOT FOUND")

    # 4. D/E section check
    print(f"\n[D/E] Checking id='ratios':")
    ratios_sec = soup.find(id="ratios")
    if ratios_sec:
        print("  FOUND <section/div id='ratios'>")
        rows = ratios_sec.find_all("tr")
        print(f"  Table rows: {len(rows)}")
        for row in rows[:20]:
            cells = row.find_all("td")
            if cells:
                label = cells[0].get_text(strip=True)
                print(f"    Row label: '{label}'")
                if any(kw in label for kw in ["Debt", "Equity", "D/E"]):
                    vals = [c.get_text(strip=True) for c in cells[1:]]
                    print(f"    *** FOUND D/E ROW: {vals}")
    else:
        print("  NOT FOUND — searching for 'Debt' anywhere in page:")
        debt_matches = soup.find_all(string=re.compile(r'Debt', re.I))
        for m in debt_matches[:10]:
            parent = m.parent
            print(f"    '{m.strip()[:50]}' in <{parent.name}> class={parent.get('class')}")

    # 5. Revenue growth / CAGR section check
    print(f"\n[Revenue Growth] Checking id='cagr' and id='profit-loss':")
    for section_id in ["cagr", "profit-loss", "growth", "compounded-growth"]:
        sec = soup.find(id=section_id)
        if sec:
            print(f"  FOUND id='{section_id}'")
            lis = sec.find_all("li")
            print(f"  <li> count: {len(lis)}")
            for li in lis[:10]:
                print(f"    li: '{li.get_text(' ', strip=True)[:80]}'")
            break
    else:
        print("  None of the expected IDs found")
        # Search for CAGR/Sales Growth text
        growth_strings = soup.find_all(string=re.compile(r'Sales Growth|Compounded|CAGR|Revenue', re.I))
        print(f"  Searching page for growth-related text ({len(growth_strings)} matches):")
        for g in growth_strings[:8]:
            parent = g.parent
            print(f"    '{g.strip()[:60]}' in <{parent.name} id='{parent.get('id')}'>")

    # 6. Raw HTML snippet around key sections (first 500 chars each)
    print(f"\n[Raw HTML snippets]")
    for keyword in ["top-ratios", "id=\"ratios\"", "id='ratios'",
                    "Debt to Equity", "Sales Growth", "id=\"cagr\""]:
        idx = html.find(keyword)
        if idx >= 0:
            print(f"\n  Found '{keyword}' at char {idx}:")
            print(f"  {html[max(0,idx-50):idx+200]}")
        else:
            print(f"\n  '{keyword}' NOT FOUND in HTML")

    await asyncio.sleep(1.5)

    print("\n[Balance Sheet] Checking id='balance-sheet':")
    bs_section = soup.find(id="balance-sheet")
    if bs_section:
        rows = bs_section.find_all("tr")
        for row in rows[:25]:
            cells = row.find_all("td")
            if cells:
                label = cells[0].get_text(strip=True)
                if any(kw in label for kw in ["Borrowing", "Equity", "Debt", "Reserve"]):
                    vals = [c.get_text(strip=True) for c in cells[1:4]]
                    print(f"  {label}: {vals}")


async def main():
    print("Screener.in Diagnostic Tool")
    print("Run this on your LOCAL machine (not in Claude's sandbox)")
    print("Requires: pip install httpx beautifulsoup4\n")

    tickers = sys.argv[1:] if len(sys.argv) > 1 else TICKERS_TO_TEST

    for ticker in tickers:
        await diagnose_ticker(ticker)
        await asyncio.sleep(2)

    print(f"\n{'='*60}")
    print("INTERPRETATION GUIDE:")
    print("="*60)
    print("""
If id='ratios' NOT FOUND:
  → Section is JS-rendered. httpx can't see it. Switch source.

If id='ratios' FOUND but D/E row missing:
  → Row label differs. Check 'Row label:' output and update
    _parse_debt_to_equity() to match the actual label.

If D/E row FOUND but values are '--':
  → Data unavailable for this company on Screener.in.
    Nothing to fix — the data doesn't exist.

If id='cagr' NOT FOUND:
  → Try id='growth' or look for 'Compounded Sales Growth' heading.
    Check the raw HTML snippets output for the actual section ID.

If revenue growth values are '--':
  → CAGR data not available. Switch to Tickertape for this field.
""")


if __name__ == "__main__":
    asyncio.run(main())