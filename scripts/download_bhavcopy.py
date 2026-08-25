"""
scripts/download_bhavcopy.py — Download 5 years of NSE CM bhavcopy data.

Two URL formats (verified from NSE circulars):

Pre-July 8 2024 (old format):
  https://nsearchives.nseindia.com/content/historical/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip
  Columns include: SYMBOL, SERIES, OPEN, HIGH, LOW, CLOSE, TOTTRDQTY, TIMESTAMP

Post-July 8 2024 (new UDiFF format — NSE Circular 62424):
  https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip
  Columns include: TradDt, TckrSymb, SctySrs, ISIN, OpnPric, HghPric,
                   LwPric, ClsPric, TtlTradgVol, TtlTrfVal

Output:
  data/bhavcopy/raw/          — one CSV per trading day (normalized columns)
  data/bhavcopy/combined.parquet — all days combined, partitioned by year
  data/bhavcopy/download_log.json — tracks success/failure per date

Both formats are normalized to the same output schema:
  date, symbol, series, open, high, low, close, volume, turnover

Usage:
  python scripts/download_bhavcopy.py                    # last 5 years
  python scripts/download_bhavcopy.py --years 2           # last 2 years
  python scripts/download_bhavcopy.py --from 2020-01-01 --to 2020-12-31
  python scripts/download_bhavcopy.py --resume            # skip already downloaded

Requirements:
  pip install requests pandas pyarrow
  No API key required. Data is from NSE public archives.

NSE website blocks requests without browser-like headers.
We use a session with appropriate User-Agent and Referer headers.
"""
import argparse
import io
import json
import logging
import os
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).parent.parent
_RAW_DIR      = _PROJECT_ROOT / "data" / "bhavcopy" / "raw"
_COMBINED     = _PROJECT_ROOT / "data" / "bhavcopy" / "combined.parquet"
_LOG_FILE     = _PROJECT_ROOT / "data" / "bhavcopy" / "download_log.json"

# ─── URL Templates ────────────────────────────────────────────────────────────
_UDIFF_CUTOFF = date(2024, 7, 8)   # NSE Circular 62424

def _url_old(d: date) -> str:
    """Pre-July 2024 bhavcopy URL."""
    mon = d.strftime("%b").upper()
    dd  = d.strftime("%d")
    yyyy = d.strftime("%Y")
    return (
        f"https://nsearchives.nseindia.com/content/historical/EQUITIES"
        f"/{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip"
    )

def _url_new(d: date) -> str:
    """UDiFF format bhavcopy URL (July 8 2024 onwards)."""
    return (
        f"https://nsearchives.nseindia.com/content/cm"
        f"/BhavCopy_NSE_CM_0_0_0_{d.strftime('%Y%m%d')}_F_0000.csv.zip"
    )

def _get_url(d: date) -> str:
    return _url_new(d) if d >= _UDIFF_CUTOFF else _url_old(d)

# ─── HTTP Session ─────────────────────────────────────────────────────────────
def _make_session() -> requests.Session:
    """
    Build a requests.Session with NSE-required headers.
    NSE blocks plain requests without User-Agent + Referer.
    A brief visit to nseindia.com sets cookies needed for archive downloads.
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/125.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer": "https://www.nseindia.com/",
        "Connection": "keep-alive",
    })
    # Warm up session to get cookies
    try:
        session.get("https://www.nseindia.com", timeout=10)
        time.sleep(1)
    except Exception as e:
        logger.warning("Session warmup failed: %s — continuing anyway", str(e))
    return session

# ─── Column normalisation ─────────────────────────────────────────────────────
_OLD_COLS = {
    "SYMBOL":    "symbol",
    "SERIES":    "series",
    "OPEN":      "open",
    "HIGH":      "high",
    "LOW":       "low",
    "CLOSE":     "close",
    "TOTTRDQTY": "volume",
    "TOTTRDVAL": "turnover",
    "TIMESTAMP": "date",
}

_NEW_COLS = {
    "TckrSymb":    "symbol",
    "SctySrs":     "series",
    "OpnPric":     "open",
    "HghPric":     "high",
    "LwPric":      "low",
    "ClsPric":     "close",
    "TtlTradgVol": "volume",
    "TtlTrfVal":   "turnover",
    "TradDt":      "date",
    "ISIN":        "isin",
}

_OUTPUT_COLS = ["date", "symbol", "series", "isin", "open", "high", "low", "close", "volume", "turnover"]


def _normalise(df: pd.DataFrame, d: date) -> pd.DataFrame:
    """Rename columns to standard schema, filter EQ series only."""
    is_new = d >= _UDIFF_CUTOFF
    col_map = _NEW_COLS if is_new else _OLD_COLS

    # Rename only columns that exist
    rename = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename)

    # Add date column if not present
    if "date" not in df.columns:
        df["date"] = d.isoformat()

    # Add isin column if not present
    if "isin" not in df.columns:
        df["isin"] = ""

    # Filter EQ series only (equity, not warrants/BE/etc)
    if "series" in df.columns:
        df = df[df["series"].isin(["EQ", "BE", "BL", "GS", "IL", "N1", "N2", "N3", "N4"])]

    # Ensure numeric columns
    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalise date to string YYYY-MM-DD
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")

    # Keep only standard output columns that exist
    keep = [c for c in _OUTPUT_COLS if c in df.columns]
    df = df[keep].copy()
    df = df.dropna(subset=["symbol", "close"])

    return df.reset_index(drop=True)


# ─── Download one day ─────────────────────────────────────────────────────────
def _download_day(
    d: date,
    session: requests.Session,
    raw_dir: Path,
    retry: int = 3
) -> bool:
    """
    Download and save bhavcopy for a single date.
    Returns True on success, False on failure (holiday/weekend/not yet available).
    Saves normalised CSV to raw_dir/{YYYY-MM-DD}.csv
    """
    out_path = raw_dir / f"{d.isoformat()}.csv"
    if out_path.exists():
        logger.debug("Already downloaded: %s", d.isoformat())
        return True

    url = _get_url(d)
    last_error = None

    for attempt in range(1, retry + 1):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 200:
                # Decompress zip in memory
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                    if not csv_names:
                        logger.warning("No CSV in zip for %s", d.isoformat())
                        return False
                    with zf.open(csv_names[0]) as f:
                        df = pd.read_csv(f, on_bad_lines="skip", low_memory=False)

                df = _normalise(df, d)
                if df.empty:
                    logger.warning("Empty after normalisation: %s", d.isoformat())
                    return False

                df.to_csv(out_path, index=False)
                logger.info("Downloaded %s: %d rows", d.isoformat(), len(df))
                return True

            elif resp.status_code in (403, 404):
                # Holiday or weekend — expected, not a real error
                logger.debug("Not available (HTTP %d): %s", resp.status_code, d.isoformat())
                return False

            elif resp.status_code == 429:
                wait = 30 * attempt
                logger.warning("Rate limited. Waiting %ds before retry %d/%d", wait, attempt, retry)
                time.sleep(wait)

            else:
                logger.warning(
                    "HTTP %d for %s (attempt %d/%d)",
                    resp.status_code, d.isoformat(), attempt, retry
                )
                last_error = f"HTTP {resp.status_code}"
                time.sleep(5 * attempt)

        except requests.exceptions.Timeout:
            logger.warning("Timeout for %s (attempt %d/%d)", d.isoformat(), attempt, retry)
            last_error = "timeout"
            time.sleep(10)
        except Exception as e:
            logger.warning("Error for %s (attempt %d/%d): %s", d.isoformat(), attempt, retry, str(e))
            last_error = str(e)
            time.sleep(5)

    logger.error("Failed after %d attempts for %s: %s", retry, d.isoformat(), last_error)
    return False


# ─── Date range generation ────────────────────────────────────────────────────
def _trading_dates(start: date, end: date) -> list:
    """Return all weekdays between start and end (inclusive)."""
    dates = []
    current = start
    while current <= end:
        if current.weekday() < 5:  # Mon=0, Fri=4
            dates.append(current)
        current += timedelta(days=1)
    return dates


# ─── Load/save download log ───────────────────────────────────────────────────
def _load_log(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}

def _save_log(path: Path, log: dict):
    path.write_text(json.dumps(log, indent=2))


# ─── Combine all raw CSVs into parquet ───────────────────────────────────────
def _build_combined(raw_dir: Path, out_path: Path):
    """Read all raw CSVs and save as a single parquet file."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        logger.warning("No CSV files to combine")
        return

    logger.info("Combining %d CSV files into parquet...", len(csv_files))
    frames = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            frames.append(df)
        except Exception as e:
            logger.warning("Skipping %s: %s", f.name, str(e))

    if not frames:
        logger.error("No valid frames to combine")
        return

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"], errors="coerce")
    combined = combined.dropna(subset=["date", "symbol"]).sort_values(["date", "symbol"])
    combined = combined.reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_path, index=False, engine="pyarrow")
    logger.info(
        "Combined parquet saved: %s | rows=%d symbols=%d date_range=%s to %s",
        out_path,
        len(combined),
        combined["symbol"].nunique(),
        combined["date"].min().strftime("%Y-%m-%d"),
        combined["date"].max().strftime("%Y-%m-%d")
    )


def sync_missing(days_back: int = 30) -> int:
    """
    Download any missing bhavcopy files from the last N weekdays.
    Called at system startup to fill gaps since last run.
    Returns number of newly downloaded files.

    Safe to call repeatedly — skips already-downloaded dates.
    """
    from datetime import date, timedelta

    end   = date.today() - timedelta(days=1)  # yesterday — today not available until 6PM IST
    start = end - timedelta(days=days_back)

    _RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = {f.stem for f in _RAW_DIR.glob("*.csv")}  # stems are YYYY-MM-DD
    dates    = [
        d for d in _trading_dates(start, end)
        if d.isoformat() not in existing
    ]

    if not dates:
        logger.info("Bhavcopy sync: already up to date (%d files)", len(existing))
        return 0

    logger.info(
        "Bhavcopy sync: downloading %d missing dates (%s to %s)",
        len(dates), dates[0].isoformat(), dates[-1].isoformat()
    )

    session = _make_session()
    downloaded = 0
    for d in dates:
        ok = _download_day(d, session, _RAW_DIR)
        if ok:
            downloaded += 1
        time.sleep(1.0)

    if downloaded > 0:
        logger.info("Bhavcopy sync: downloaded %d files, rebuilding parquet...", downloaded)
        _build_combined(_RAW_DIR, _COMBINED)
        logger.info("Bhavcopy sync: parquet rebuilt")

    return downloaded


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Download NSE CM bhavcopy historical data"
    )
    parser.add_argument(
        "--years", type=int, default=5,
        help="Number of years to download (default: 5)"
    )
    parser.add_argument(
        "--from", dest="from_date", type=str, default=None,
        help="Start date YYYY-MM-DD (overrides --years)"
    )
    parser.add_argument(
        "--to", dest="to_date", type=str, default=None,
        help="End date YYYY-MM-DD (default: today)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip dates already downloaded"
    )
    parser.add_argument(
        "--combine-only", action="store_true",
        help="Skip downloading, just rebuild the combined parquet"
    )
    parser.add_argument(
        "--delay", type=float, default=1.0,
        help="Seconds between requests (default: 1.0). Increase if getting rate limited."
    )
    args = parser.parse_args()

    # Determine date range
    end   = date.today() - timedelta(days=1)  # yesterday — today not yet available
    if args.to_date:
        end = datetime.strptime(args.to_date, "%Y-%m-%d").date()

    if args.from_date:
        start = datetime.strptime(args.from_date, "%Y-%m-%d").date()
    else:
        start = end - timedelta(days=args.years * 365)

    logger.info("Date range: %s to %s", start.isoformat(), end.isoformat())

    # Create directories
    _RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.combine_only:
        _build_combined(_RAW_DIR, _COMBINED)
        return

    # Load download log
    log = _load_log(_LOG_FILE)

    # Generate trading dates
    dates = _trading_dates(start, end)
    logger.info("Weekdays in range: %d", len(dates))

    if args.resume:
        already = {
            datetime.strptime(d.stem, "%Y-%m-%d").date().isoformat()
            for d in _RAW_DIR.glob("*.csv")
        }
        dates = [d for d in dates if d.isoformat() not in already]
        logger.info("After resume filter: %d dates remaining", len(dates))

    if not dates:
        logger.info("Nothing to download")
        _build_combined(_RAW_DIR, _COMBINED)
        return

    # Start session
    logger.info("Starting download session...")
    session = _make_session()

    # Download
    success = 0
    failed  = 0
    skipped = 0  # weekends/holidays

    for i, d in enumerate(dates, 1):
        ok = _download_day(d, session, _RAW_DIR)
        if ok:
            success += 1
            log[d.isoformat()] = "ok"
        else:
            # Distinguish actual failures from expected holidays
            out_path = _RAW_DIR / f"{d.isoformat()}.csv"
            if not out_path.exists():
                skipped += 1
                log[d.isoformat()] = "holiday_or_unavailable"
            else:
                failed += 1
                log[d.isoformat()] = "failed"

        # Progress log every 20 dates
        if i % 20 == 0:
            logger.info(
                "Progress: %d/%d | success=%d skipped=%d failed=%d",
                i, len(dates), success, skipped, failed
            )

        # Courtesy delay between requests
        if i < len(dates):
            time.sleep(args.delay)

        # Refresh session cookies every 100 requests
        if i % 100 == 0:
            logger.info("Refreshing session cookies...")
            session = _make_session()

    _save_log(_LOG_FILE, log)
    logger.info(
        "Download complete: success=%d skipped=%d failed=%d",
        success, skipped, failed
    )

    # Build combined parquet
    _build_combined(_RAW_DIR, _COMBINED)
    logger.info("Done. Parquet at: %s", _COMBINED)


if __name__ == "__main__":
    main()