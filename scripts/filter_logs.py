"""
scripts/filter_logs.py — Extract relevant lines from trading system logs.

Usage:
    python scripts/filter_logs.py                          # today's log, all categories
    python scripts/filter_logs.py --date 2026-08-24        # specific date
    python scripts/filter_logs.py --category cycle         # specific category
    python scripts/filter_logs.py --category errors        # errors and criticals only
    python scripts/filter_logs.py --tail 50                # last N matching lines
    python scripts/filter_logs.py --search "BAJAJ-AUTO"    # free text search

Categories:
    all         everything relevant (default)
    cycle       cycle start/complete/duration/skips
    signals     signal cache hits/misses
    gemini      LLM routing decisions
    trades      entries, exits, auto-approvals
    monitor     position monitor, watermarks, reversal gates
    rotation    capital rotation decisions
    errors      ERROR and CRITICAL only
    regime      market regime classification
    cooldown    no-trade cooldown and suppression gates
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

# ── Pattern groups — each is a list of regex patterns ─────────────────────────
PATTERNS = {
    "cycle": [
        r"=== Analysis cycle",
        r"Analysis cycle skipped",
        r"Analysis cycle: available cash",
        r"Analysis cycle: \d+/\d+ positions",
        r"=== Analysis cycle complete",
        r"Scheduler started",
        r"cycle starting",
        r"cycle complete",
        r"tickers_processed",
        r"Skipping watchlist",
        r"skipping ticker analysis",
        r"duration_seconds",
    ],
    "signals": [
        r"Signal cache",
        r"cache HIT",
        r"cache MISS",
        r"reusing today.s signals",
        r"skipping 3 LLM",
        r"regenerating",
        r"signal-rejected",
        r"no-trade entries today",
    ],
    "gemini": [
        r"LLM routed:",
        r"tier=gemini",
        r"tier=ollama",
        r"tier=azure",
        r"Gemini",
        r"RPD budget",
        r"quota exhausted",
        r"Gemini 429",
    ],
    "trades": [
        r"AUTO-APPROVAL",
        r"AUTO_APPROVED",
        r"Trade (saved|closed|opened)",
        r"Entry order placed",
        r"Close order placed",
        r"Stop order placed",
        r"scale.out trigger",
        r"Scale reentry",
        r"Position trigger",
        r"target_hit|stop_hit|reversal_detected|scale_out",
        r"net_pnl=",
        r"thesis pending review",
        r"thesis approved",
        r"TRADE:.*direction",
        r"execute_approved_thesis",
    ],
    "monitor": [
        r"Monitor: \w+ trailing stop",
        r"Monitor: \w+ reversal gates",
        r"Monitor: \w+ LLM reversal",
        r"Monitor: \w+ reversal decision",
        r"Monitor: \w+ new high watermark",
        r"Position monitor",
        r"Positions triggered",
        r"monitor_positions",
    ],
    "rotation": [
        r"Capital rotation",
        r"capital_rotation",
        r"weakness_score",
        r"candidate.*strength",
        r"rotation JUSTIFIED",
        r"rotation not justified",
    ],
    "errors": [
        r"\| ERROR\s+\|",
        r"\| CRITICAL\s+\|",
        r"\| WARNING\s+\|",
        r"Exception",
        r"Traceback",
        r"failed:",
        r"CRITICAL:",
    ],
    "regime": [
        r"market.regime",
        r"classify_market_regime",
        r"bull_trend|bear_trend|sideways",
        r"regime.*classified",
        r"NIFTY",
    ],
    "cooldown": [
        r"Short thesis suppressed",
        r"SHORT_SUPPRESSED",
        r"INSUFFICIENT_ALIGNED",
        r"signal-based.*retry",
        r"no-trade cooldown",
        r"Skipping.*no-trade entries",
        r"Skipping.*regime",
        r"cash.*below minimum",
    ],
}

# Combine all patterns for "all" category
PATTERNS["all"] = [p for patterns in PATTERNS.values() for p in patterns]


def find_log_file(log_dir: Path, target_date: str) -> Path | None:
    """Find the log file for a given date. Tries common naming patterns."""
    candidates = [
        log_dir / f"trading_{target_date}.log",
        log_dir / f"app_{target_date}.log",
        log_dir / f"{target_date}.log",
        log_dir / "trading.log",
        log_dir / "app.log",
        log_dir / "trading_agent.log",
    ]
    for path in candidates:
        if path.exists():
            return path

    # Try finding any .log file modified today
    log_files = sorted(log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if log_files:
        return log_files[0]

    return None


def filter_lines(
    log_path: Path,
    patterns: list[str],
    target_date: str | None,
    search: str | None,
    tail: int | None,
) -> list[tuple[int, str]]:
    """
    Filter log file lines matching any of the given patterns.
    Optionally filter by date prefix and free-text search.
    Returns list of (line_number, line) tuples.
    """
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
    date_prefix = target_date  # e.g. "2026-08-24"
    search_re = re.compile(search, re.IGNORECASE) if search else None

    matches = []

    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for lineno, line in enumerate(f, 1):
                line = line.rstrip()

                # Date filter
                if date_prefix and date_prefix not in line:
                    continue

                # Pattern filter
                if not any(p.search(line) for p in compiled):
                    continue

                # Optional free text filter
                if search_re and not search_re.search(line):
                    continue

                matches.append((lineno, line))

    except FileNotFoundError:
        print(f"ERROR: Log file not found: {log_path}", file=sys.stderr)
        sys.exit(1)
    except PermissionError:
        print(f"ERROR: Cannot read log file: {log_path}", file=sys.stderr)
        sys.exit(1)

    if tail:
        matches = matches[-tail:]

    return matches


def print_results(
    matches: list[tuple[int, str]],
    category: str,
    log_path: Path,
    target_date: str | None,
):
    total = len(matches)
    sep = "─" * 70

    print(f"\n{sep}")
    print(f"  Log filter: category={category}  date={target_date or 'all'}")
    print(f"  File: {log_path}")
    print(f"  Matches: {total}")
    print(sep)

    if not matches:
        print("  No matching lines found.")
        print(sep)
        return

    # Group by approximate time block for readability
    current_hour = None
    for lineno, line in matches:
        # Extract hour from timestamp if present
        hour_match = re.search(r"\d{4}-\d{2}-\d{2} (\d{2}):", line)
        hour = hour_match.group(1) if hour_match else None

        if hour and hour != current_hour:
            current_hour = hour
            print(f"\n  ── {target_date or ''} {hour}:xx ──")

        # Colorize ERROR/CRITICAL/WARNING if terminal supports it
        if "| ERROR" in line or "ERROR" in line[:50]:
            prefix = "  ❌ "
        elif "CRITICAL" in line[:50]:
            prefix = "  🔴 "
        elif "WARNING" in line[:50]:
            prefix = "  ⚠️  "
        elif any(kw in line for kw in ["HIT", "APPROVED", "scale_out", "target_hit"]):
            prefix = "  ✅ "
        elif any(kw in line for kw in ["BLOCKED", "suppressed", "failed", "CRITICAL"]):
            prefix = "  ❌ "
        else:
            prefix = "     "

        print(f"{prefix}[{lineno:5d}] {line}")

    print(f"\n{sep}")
    print(f"  Total: {total} lines matched")
    print(sep)


def main():
    # Windows consoles often default to cp1252, while the log output contains
    # symbols such as ₹ and the report uses Unicode separators/icons.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Filter trading system logs by category and date"
    )
    parser.add_argument(
        "--log-dir", default="logs",
        help="Directory containing log files (default: logs/)"
    )
    parser.add_argument(
        "--log-file", default=None,
        help="Specific log file path (overrides --log-dir)"
    )
    parser.add_argument(
        "--date", default=str(date.today()),
        help=f"Date to filter (YYYY-MM-DD, default: today {date.today()})"
    )
    parser.add_argument(
        "--all-dates", action="store_true",
        help="Don't filter by date — scan entire log file"
    )
    parser.add_argument(
        "--category",
        choices=list(PATTERNS.keys()),
        default="all",
        help="Log category to filter (default: all)"
    )
    parser.add_argument(
        "--search", default=None,
        help="Additional free-text filter (regex supported)"
    )
    parser.add_argument(
        "--tail", type=int, default=None,
        help="Show only last N matching lines"
    )
    parser.add_argument(
        "--list-categories", action="store_true",
        help="List available categories and exit"
    )
    args = parser.parse_args()

    if args.list_categories:
        print("\nAvailable categories:")
        for cat, patterns in PATTERNS.items():
            if cat == "all":
                continue
            print(f"  {cat:<12} — {len(patterns)} patterns")
        print()
        return

    # Resolve log file
    if args.log_file:
        log_path = Path(args.log_file)
    else:
        log_dir = Path(args.log_dir)
        if not log_dir.exists():
            # Try common alternative locations
            for alt in [".", "trading_agent/logs", "../logs"]:
                alt_path = Path(alt)
                if alt_path.exists():
                    log_dir = alt_path
                    break

        log_path = find_log_file(log_dir, args.date)
        if log_path is None:
            print(
                f"ERROR: No log file found in {log_dir}. "
                f"Use --log-file to specify path.",
                file=sys.stderr
            )
            sys.exit(1)

    target_date = None if args.all_dates else args.date
    patterns = PATTERNS[args.category]

    matches = filter_lines(log_path, patterns, target_date, args.search, args.tail)
    print_results(matches, args.category, log_path, target_date)


if __name__ == "__main__":
    main()
