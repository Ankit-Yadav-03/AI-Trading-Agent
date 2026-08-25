"""
scripts/download_instruments.py — Download NSE instruments master from Upstox
and build config/nse_instruments.json (ticker → instrument_key mapping).

Upstox publishes the full instruments master as a JSON/CSV file daily at:
  https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz

This script:
  1. Downloads NSE.json.gz from Upstox assets
  2. Filters for NSE_EQ segment (equity only, not F&O)
  3. Builds a dict: {trading_symbol: "NSE_EQ|<isin>"}
  4. Saves to config/nse_instruments.json

Run once before first startup, then weekly to pick up new listings:
  python scripts/download_instruments.py

No API key required — this is a public file from Upstox.
"""
import gzip
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
_OUTPUT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "config", "nse_instruments.json"
)

# Default Nifty 50 tickers we want to trade — ensures these are always included
_TARGET_TICKERS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
    "HINDUNILVR", "ITC", "SBIN", "BAJFINANCE", "WIPRO",
    "AXISBANK", "KOTAKBANK", "LT", "ASIANPAINT", "MARUTI",
    "SUNPHARMA", "TITAN", "ULTRACEMCO", "TECHM", "HCLTECH",
    "ADANIPORTS", "POWERGRID", "NTPC", "ONGC", "COALINDIA",
    "TMPV", "TATASTEEL", "JSWSTEEL", "HINDALCO", "GRASIM",
    "CIPLA", "DRREDDY", "DIVISLAB", "APOLLOHOSP", "EICHERMOT",
    "HEROMOTOCO", "BHARTIARTL", "NESTLEIND", "BAJAJ-AUTO", "BAJAJFINSV",
    "BPCL", "INDUSINDBK", "M&M", "BRITANNIA", "ADANIENT",
    "SBILIFE", "HDFCLIFE", "TATACONSUM", "VEDL", "UPL"
]


def download_and_build():
    os.makedirs(os.path.dirname(_OUTPUT_FILE), exist_ok=True)

    print(f"Downloading NSE instruments from Upstox...")
    print(f"URL: {_INSTRUMENTS_URL}")

    try:
        req = urllib.request.Request(
            _INSTRUMENTS_URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            compressed_data = response.read()
    except Exception as e:
        print(f"ERROR: Failed to download instruments file: {e}")
        print("Check your internet connection and try again.")
        sys.exit(1)

    print(f"Downloaded {len(compressed_data):,} bytes. Decompressing...")

    try:
        json_data = gzip.decompress(compressed_data).decode("utf-8")
        instruments = json.loads(json_data)
    except Exception as e:
        print(f"ERROR: Failed to decompress/parse instruments: {e}")
        sys.exit(1)

    print(f"Total instruments in file: {len(instruments):,}")

    # Filter NSE_EQ equity instruments only
    # Upstox instrument format fields (from their JSON):
    # instrument_key, exchange, trading_symbol, isin, instrument_type, segment, etc.
    mapping = {}
    found_targets = set()
    all_equity_count = 0

    for item in instruments:
        segment = item.get("segment", "")
        exchange = item.get("exchange", "")
        instrument_type = item.get("instrument_type", "")
        trading_symbol = item.get("trading_symbol", "")
        instrument_key = item.get("instrument_key", "")
        isin = item.get("isin", "")

        # Only NSE equity (not F&O, not indices as EQ)
        if segment == "NSE_EQ" and instrument_type == "EQ" and isin and instrument_key:
            all_equity_count += 1
            mapping[trading_symbol.upper()] = instrument_key
            if trading_symbol.upper() in _TARGET_TICKERS:
                found_targets.add(trading_symbol.upper())

    print(f"NSE_EQ equity instruments found: {all_equity_count:,}")
    print(f"Target Nifty 50 tickers found: {len(found_targets)}/{len(_TARGET_TICKERS)}")

    missing = set(_TARGET_TICKERS) - found_targets
    if missing:
        print(f"WARNING: These target tickers not found: {sorted(missing)}")
        print("They may have different symbols in Upstox. Check manually.")

    # Save to config/nse_instruments.json
    with open(_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, sort_keys=True)

    print(f"\nSaved {len(mapping):,} ticker→instrument_key mappings to:")
    print(f"  {_OUTPUT_FILE}")

    # Show sample of target tickers
    print("\nSample mappings for target tickers:")
    for ticker in sorted(found_targets)[:10]:
        print(f"  {ticker}: {mapping[ticker]}")

    print("\nDone. Run this script weekly to pick up new listings.")


if __name__ == "__main__":
    download_and_build()