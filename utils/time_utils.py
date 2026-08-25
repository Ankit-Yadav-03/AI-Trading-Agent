# utils/time_utils.py
from datetime import datetime, date
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

def now_ist() -> datetime:
    """Timezone-aware IST datetime. Use for calculations and comparisons."""
    return datetime.now(IST)

def now_ist_naive() -> datetime:
    """Naive IST datetime for DB storage. tzinfo stripped — matches DB column type."""
    return datetime.now(IST).replace(tzinfo=None)

def today_ist() -> date:
    """Current IST date. Use for all date boundary queries against DB."""
    return datetime.now(IST).date()