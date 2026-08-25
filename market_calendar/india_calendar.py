"""
market_calendar/india_calendar.py — INCalendar(MarketCalendarInterface)

NSE market hours: 09:15–15:30 IST (Asia/Kolkata)
Pre-open session: 09:00–09:15 (not counted as trading open)
Holiday calendar: pandas_market_calendars uses "NSE" exchange calendar.
pandas_market_calendars confirmed to include NSE (verified from changelog).

High-impact events loaded from config/india_events.json.
"""
import json
import logging
import os
from datetime import datetime, date, timedelta

import pandas_market_calendars as mcal
import pytz

from market_calendar.base import MarketCalendarInterface

logger = logging.getLogger(__name__)

_NSE_EXCHANGE = "NSE"
_IST_TIMEZONE = "Asia/Kolkata"
_MARKET_OPEN_HOUR = 9
_MARKET_OPEN_MINUTE = 15
_MARKET_CLOSE_HOUR = 15
_MARKET_CLOSE_MINUTE = 30

_EVENTS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "config", "india_events.json"
)


class INCalendar(MarketCalendarInterface):
    """
    NSE market calendar.
    Uses pandas_market_calendars NSE exchange calendar for holiday schedule.
    Falls back to weekday + time check if calendar unavailable.
    """

    def __init__(self):
        self._tz = pytz.timezone(_IST_TIMEZONE)
        self._events = self._load_events()

        try:
            self._calendar = mcal.get_calendar(_NSE_EXCHANGE)
            logger.info(
                "INCalendar initialized with pandas_market_calendars NSE. "
                "Timezone: %s", _IST_TIMEZONE
            )
        except Exception as e:
            logger.warning(
                "Could not load NSE calendar from pandas_market_calendars: %s. "
                "Will use weekday + time fallback.", str(e)
            )
            self._calendar = None

    def _load_events(self) -> list:
        """Load India high-impact events from config/india_events.json."""
        if not os.path.exists(_EVENTS_FILE):
            logger.warning("india_events.json not found at %s", _EVENTS_FILE)
            return []
        try:
            with open(_EVENTS_FILE, "r") as f:
                raw = json.load(f)
            events = []
            for item in raw:
                try:
                    events.append({
                        "name": item["name"],
                        "date": datetime.strptime(item["date"], "%Y-%m-%d").date(),
                        "impact": item["impact"]
                    })
                except Exception:
                    continue
            logger.info("Loaded %d India market events", len(events))
            return events
        except Exception as e:
            logger.warning("Failed to load india_events.json: %s", str(e))
            return []

    def _now_ist(self) -> datetime:
        """Current time in IST."""
        return datetime.now(self._tz)

    def _is_nse_trading_time(self, now: datetime) -> bool:
        """Check if current IST time is within NSE trading hours."""
        open_time = now.replace(
            hour=_MARKET_OPEN_HOUR,
            minute=_MARKET_OPEN_MINUTE,
            second=0, microsecond=0
        )
        close_time = now.replace(
            hour=_MARKET_CLOSE_HOUR,
            minute=_MARKET_CLOSE_MINUTE,
            second=0, microsecond=0
        )
        return open_time <= now <= close_time

    def is_market_open_now(self) -> bool:
        """Return True if NSE is currently open for trading."""
        now = self._now_ist()

        # Weekend check first — always closed
        if now.weekday() >= 5:
            return False

        # Check if today is a trading day
        if not self.is_trading_day(now.date()):
            return False

        return self._is_nse_trading_time(now)

    def is_trading_day(self, d: date) -> bool:
        """Return True if the given date is a valid NSE trading day."""
        # Weekend is never a trading day
        if d.weekday() >= 5:
            return False

        if self._calendar is not None:
            try:
                date_str = d.strftime("%Y-%m-%d")
                schedule = self._calendar.schedule(
                    start_date=date_str,
                    end_date=date_str
                )
                return not schedule.empty
            except Exception as e:
                logger.warning(
                    "NSE calendar schedule check failed for %s: %s. "
                    "Using weekday fallback.", d, str(e)
                )
        # Fallback: assume weekday = trading day (no holiday knowledge)
        return True

    def market_open_time(self) -> datetime:
        """Return today's NSE open as IST timezone-aware datetime."""
        now = self._now_ist()
        return now.replace(
            hour=_MARKET_OPEN_HOUR,
            minute=_MARKET_OPEN_MINUTE,
            second=0, microsecond=0
        )

    def market_close_time(self) -> datetime:
        """Return today's NSE close as IST timezone-aware datetime."""
        now = self._now_ist()
        return now.replace(
            hour=_MARKET_CLOSE_HOUR,
            minute=_MARKET_CLOSE_MINUTE,
            second=0, microsecond=0
        )

    def minutes_to_open(self) -> int:
        """Return minutes until NSE opens. 0 if already open or past open."""
        now = self._now_ist()
        open_time = self.market_open_time()
        if now >= open_time:
            return 0
        return int((open_time - now).total_seconds() / 60)

    def minutes_to_close(self) -> int:
        """Return minutes until NSE closes. 0 if already closed."""
        now = self._now_ist()
        close_time = self.market_close_time()
        if now >= close_time:
            return 0
        return int((close_time - now).total_seconds() / 60)

    def get_trading_timezone(self) -> str:
        """Return IST timezone string."""
        return _IST_TIMEZONE

    def get_upcoming_high_impact_events(self, days_ahead: int) -> list:
        """Return upcoming India high-impact events within N days."""
        today = date.today()
        cutoff = today + timedelta(days=days_ahead)
        upcoming = [
            {
                "name": e["name"],
                "date": e["date"],
                "impact": e["impact"]
            }
            for e in self._events
            if today <= e["date"] <= cutoff
        ]
        upcoming.sort(key=lambda x: x["date"])
        return upcoming