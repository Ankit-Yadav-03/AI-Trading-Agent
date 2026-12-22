"""
utils/trading_calendar.py — NSE Trading Day Utilities

Provides trading-day-aware date arithmetic for the earnings blackout logic.
No external dependencies — uses NSE's known holiday schedule.

Why this matters:
  Calendar day arithmetic misfires around weekends and holidays.
  A stock reporting Friday should be blocked for 5 *trading* days post-earnings,
  not 5 calendar days (which would clear on Wednesday, missing Thursday/Friday risk).
  Similarly, pre-earnings blackout should count 5 trading days back, not calendar days.

Usage:
  from utils.trading_calendar import trading_days_between

  days = trading_days_between(earnings_date, today)
  # Positive = to_date is N trading days after from_date
  # Negative = to_date is N trading days before from_date
"""

from datetime import date, datetime, timedelta
from typing import Optional

from utils.time_utils import today_ist

# ── NSE Holiday Schedule ──────────────────────────────────────────────────────
# Public holidays on which NSE is closed (non-Saturday, non-Sunday).
# Update this list at the start of each calendar year.
# Source: NSE India official holiday list.

NSE_HOLIDAYS_2026: set[date] = {
    date(2026, 1, 26),   # Republic Day
    date(2026, 2, 19),   # Chhatrapati Shivaji Maharaj Jayanti
    date(2026, 3, 2),    # Mahashivratri
    date(2026, 3, 25),   # Holi
    date(2026, 4, 2),    # Ram Navami
    date(2026, 4, 3),    # Good Friday (tentative — check NSE circular)
    date(2026, 4, 14),   # Dr. Ambedkar Jayanti / Baisakhi
    date(2026, 5, 1),    # Maharashtra Day
    date(2026, 6, 15),   # Id-ul-Adha (Bakri Id) — tentative
    date(2026, 8, 15),   # Independence Day
    date(2026, 8, 27),   # Ganesh Chaturthi
    date(2026, 10, 2),   # Gandhi Jayanti / Dussehra — tentative
    date(2026, 10, 20),  # Diwali Laxmi Puja — tentative
    date(2026, 10, 21),  # Diwali Balipratipada — tentative
    date(2026, 11, 4),   # Gurunanak Jayanti — tentative
    date(2026, 12, 25),  # Christmas
}

# Combine all known holidays across years for robustness
NSE_HOLIDAYS: set[date] = NSE_HOLIDAYS_2026


def is_trading_day(d: date) -> bool:
    """Return True if NSE is open on date d."""
    return d.weekday() < 5 and d not in NSE_HOLIDAYS  # Mon-Fri, not a holiday


def trading_days_between(from_date: date, to_date: date) -> int:
    """
    Count trading days between two dates.

    Returns:
      Positive int — to_date is N trading days AFTER from_date
      Negative int — to_date is N trading days BEFORE from_date
      Zero         — same trading day

    Example:
      earnings = date(2026, 7, 31)  # Thursday
      today    = date(2026, 8, 3)   # Monday (after Sat/Sun holiday)
      trading_days_between(earnings, today) → -1  (only 1 trading day has passed)
    """
    if from_date == to_date:
        return 0

    sign = 1 if to_date > from_date else -1
    start = min(from_date, to_date)
    end   = max(from_date, to_date)

    count = 0
    current = start + timedelta(days=1)  # Don't count start date itself
    while current <= end:
        if is_trading_day(current):
            count += 1
        current += timedelta(days=1)

    return sign * count


def is_in_earnings_blackout(
    earnings_date,
    today=None,
    window: int = 5,
) -> bool:
    """
    Return True when today is within `window` trading days of earnings_date,
    counting both before and after the earnings date.

    Accepts date or datetime objects (time components are ignored). When
    `today` is omitted, the current IST date is used.
    """
    def _as_date(value) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        raise TypeError(f"expected date or datetime, got {type(value).__name__}")

    ed = _as_date(earnings_date)
    current = today_ist() if today is None else _as_date(today)
    return abs(trading_days_between(ed, current)) <= window


def trading_days_to_earnings(earnings_date_iso: str) -> Optional[int]:
    """
    Convenience wrapper.
    Returns trading days between today and earnings_date.
    Negative = past, Positive = future, Zero = today.
    """
    try:
        ed = date.fromisoformat(earnings_date_iso)
        return trading_days_between(ed, date.today())
    except (ValueError, TypeError):
        return None