"""
scripts/verify_instruments.py — Verify nse_instruments.json against watchlist.

Checks that every ticker in the SQLite watchlist has a valid instrument_key
in config/nse_instruments.json, and that the key format is correct.

Also prints the instrument_key for each ticker so you can verify manually
against the Upstox instruments master before the first live run.

Usage:
  python scripts/verify_instruments.py

Output:
  - PASS / FAIL per ticker
  - Summary count
  - Any tickers missing from the instruments file
  - Any tickers with malformed instrument keys

No API key or network access required — reads local files only.
"""
import asyncio
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

_PROJECT_ROOT   = Path(__file__).parent.parent
_INSTRUMENTS_FILE = _PROJECT_ROOT / "config" / "nse_instruments.json"

# Upstox instrument_key format for NSE equity: "NSE_EQ|<ISIN>"
# ISIN format: 2 uppercase letters + 10 alphanumeric chars
_ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{10}$")
_KEY_PATTERN  = re.compile(r"^NSE_EQ\|[A-Z]{2}[A-Z0-9]{10}$")


def _load_instruments() -> dict:
    if not _INSTRUMENTS_FILE.exists():
        print(f"ERROR: {_INSTRUMENTS_FILE} not found.")
        print("Run: python scripts/download_instruments.py")
        sys.exit(1)
    with open(_INSTRUMENTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


async def _get_watchlist_tickers() -> list:
    """Load active tickers from SQLite watchlist."""
    try:
        from models.database import init_db, AsyncSessionLocal
        from models.signal import WatchlistItem
        from sqlalchemy import select

        await init_db()
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(WatchlistItem).where(WatchlistItem.active == 1)
            )
            items = result.scalars().all()
            return [item.ticker for item in items]
    except Exception as e:
        print(f"WARNING: Could not load watchlist from DB: {e}")
        print("Using default Nifty 50 tickers instead.")
        return [
            "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
            "HINDUNILVR", "ITC", "SBIN", "BAJFINANCE", "WIPRO"
        ]


def _verify_key(ticker: str, key: str) -> tuple:
    """
    Verify instrument_key format.
    Returns (is_valid: bool, issue: str)
    """
    if not key:
        return False, "empty key"
    if not _KEY_PATTERN.match(key):
        return False, f"invalid format: '{key}' (expected NSE_EQ|<ISIN>)"
    isin = key.split("|")[1]
    if not _ISIN_PATTERN.match(isin):
        return False, f"invalid ISIN: '{isin}'"
    return True, ""


def main():
    print()
    print("=" * 60)
    print("  NSE Instruments Verification")
    print("=" * 60)

    # Load instruments
    instruments = _load_instruments()
    print(f"\nInstruments file: {_INSTRUMENTS_FILE}")
    print(f"Total entries: {len(instruments):,}")

    # Load watchlist
    tickers = asyncio.run(_get_watchlist_tickers())
    print(f"\nWatchlist tickers: {len(tickers)}")
    print()

    # Verify each ticker
    passed  = []
    failed  = []
    missing = []

    print(f"{'Ticker':<15} {'Status':<8} {'Instrument Key':<35} {'ISIN'}")
    print("-" * 80)

    for ticker in sorted(tickers):
        key = instruments.get(ticker.upper())

        if key is None:
            print(f"{ticker:<15} {'MISSING':<8} {'—':<35} —")
            missing.append(ticker)
            failed.append(ticker)
            continue

        is_valid, issue = _verify_key(ticker, key)
        isin = key.split("|")[1] if "|" in key else "?"

        if is_valid:
            print(f"{ticker:<15} {'PASS':<8} {key:<35} {isin}")
            passed.append(ticker)
        else:
            print(f"{ticker:<15} {'FAIL':<8} {key:<35} {issue}")
            failed.append(ticker)

    # Summary
    print()
    print("=" * 60)
    print(f"  PASS:    {len(passed)}/{len(tickers)}")
    print(f"  FAIL:    {len(failed)}/{len(tickers)}")
    if missing:
        print(f"  MISSING: {', '.join(missing)}")
    print("=" * 60)

    if missing:
        print()
        print("Missing tickers — possible causes:")
        print("  1. Ticker symbol differs in Upstox vs NSE (e.g. M&M vs MM)")
        print("  2. Instruments file is stale — run: python scripts/download_instruments.py")
        print("  3. Stock is suspended or delisted")
        print()
        print("To find the correct symbol, search the instruments file:")
        for t in missing:
            print(f"  python -c \"import json; d=json.load(open('config/nse_instruments.json')); "
                  f"[print(k,v) for k,v in d.items() if '{t[:4]}' in k]\"")

    if failed and not missing:
        print()
        print("All failures are format issues. Re-run download_instruments.py")
        print("to refresh the instruments file.")

    if not failed:
        print()
        print("All tickers verified. System is ready for live data.")

    print()
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()