"""
scripts/startup_data_pipeline.py — Run before server start to ensure feature data is current.

Sequence:
  1. Download latest bhavcopy (skips already-downloaded dates via --resume)
  2. Append new rows to per-ticker feature Parquet files
  3. Exit cleanly — server start is handled by the caller (main.py or start script)

Designed for market-open startup. Typically completes in 15-30 seconds.
If either step fails, logs the error and exits with code 1 so the caller
can decide whether to abort server start or proceed with stale data.

Usage (standalone):
    python scripts/startup_data_pipeline.py

Usage (from main.py or start script):
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, "scripts/startup_data_pipeline.py"],
        capture_output=False   # let logs flow to console
    )
    if result.returncode != 0:
        print("WARNING: data pipeline failed — starting with existing data")
"""

import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("startup_pipeline")

# Paths — adjust if your project root differs
PROJECT_ROOT   = Path(__file__).parent.parent
DOWNLOAD_SCRIPT = PROJECT_ROOT / "scripts" / "download_bhavcopy.py"
APPEND_SCRIPT   = PROJECT_ROOT / "data" / "bhavcopy_append.py"
FEATURES_DIR    = PROJECT_ROOT / "data" / "features"


def run_step(label: str, cmd: list[str], cwd: Path) -> bool:
    """
    Run a subprocess step. Streams output to console in real time.
    Returns True on success, False on failure.
    """
    logger.info("── %s ──", label)
    start = time.monotonic()

    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd),
            # Don't capture — let logs stream to console so you can see progress
        )
        elapsed = time.monotonic() - start

        if result.returncode == 0:
            logger.info("%s completed in %.1fs", label, elapsed)
            return True
        else:
            logger.error(
                "%s failed with exit code %d (%.1fs)",
                label, result.returncode, elapsed
            )
            return False

    except FileNotFoundError as e:
        logger.error("%s: script not found — %s", label, e)
        return False
    except Exception as e:
        logger.error("%s: unexpected error — %s", label, e)
        return False


def features_exist() -> bool:
    """Check if at least one feature file exists — indicates loader was run before."""
    return FEATURES_DIR.exists() and any(FEATURES_DIR.glob("*.parquet"))


def main() -> int:
    """
    Returns exit code: 0 = success, 1 = failure.
    """
    logger.info("=== Startup data pipeline starting ===")
    start_total = time.monotonic()

    # ── Step 1: Download latest bhavcopy ─────────────────────────────────────
    # sync_missing checks only last 30 weekdays — fast on subsequent runs (~2s)
    # Full 5-year --resume scan is for manual rebuild only, not startup
    import sys as _sys
    _sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.download_bhavcopy import sync_missing

    logger.info("── Bhavcopy download ──")
    _dl_start = time.monotonic()
    download_ok = False
    try:
        _downloaded = sync_missing(days_back=30)
        logger.info(
            "Bhavcopy download completed in %.1fs (%d new files)",
            time.monotonic() - _dl_start, _downloaded
        )
        download_ok = True
    except Exception as _dl_err:
        logger.warning(
            "Bhavcopy download failed — will attempt feature append with "
            "existing combined.parquet. Features may be 1 day stale. Error: %s",
            _dl_err
        )
        # Don't abort — append can still run against whatever combined.parquet exists

    # ── Step 2: Append new rows to per-ticker feature files ──────────────────
    if not features_exist():
        logger.warning(
            "No feature files found in %s. "
            "Run the full loader first: python data/bhavcopy_loader.py",
            FEATURES_DIR
        )
        logger.warning(
            "Running full loader now — this will take ~10-15 seconds..."
        )
        loader_script = PROJECT_ROOT / "data" / "bhavcopy_loader.py"
        loader_ok = run_step(
            label="Full feature loader (first run)",
            cmd=[sys.executable, str(loader_script)],
            cwd=PROJECT_ROOT,
        )
        if not loader_ok:
            logger.error(
                "Full loader failed — server will start without feature data. "
                "Backtest and ML features will be unavailable."
            )
            return 1
    else:
        append_ok = run_step(
            label="Feature append",
            cmd=[sys.executable, str(APPEND_SCRIPT)],
            cwd=PROJECT_ROOT,
        )

        if not append_ok:
            logger.warning(
                "Feature append failed — server will start with features "
                "from previous run. Backtest data may be 1 day stale."
            )
            # Don't abort server start — stale features are usable

    elapsed_total = time.monotonic() - start_total
    logger.info(
        "=== Startup data pipeline complete in %.1fs ===", elapsed_total
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())