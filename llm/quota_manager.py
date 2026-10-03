"""
llm/quota_manager.py — Daily LLM quota tracker.
Tracks API usage per tier in SQLite. Resets at midnight local time.
Prevents overage on free-tier APIs (NVIDIA NIM, Gemini, Azure).
"""
import logging
from datetime import date

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from utils.time_utils import now_ist_naive, today_ist
from models.signal import QuotaUsage

logger = logging.getLogger(__name__)

_TIER_QUOTAS = {
    "nvidia": settings.NVIDIA_DAILY_QUOTA,
    "gemini": settings.GEMINI_DAILY_QUOTA,
    "gemini_lite": settings.GEMINI_LITE_DAILY_QUOTA,   # Gemini 3.5 Flash Lite — 500 RPD free tier (analysis agents)
    "azure":  settings.AZURE_DAILY_QUOTA,
    "ollama": 9999999,  # Local — no quota limit
}


class QuotaManager:
    """
    Manages daily API call quotas for each LLM tier.
    Uses SQLite for persistence across restarts.
    """

    def __init__(self, db_session_factory):
        self._session_factory = db_session_factory

    def _today_str(self) -> str:
        return date.today().isoformat()

    async def _get_or_create_record(
        self, session: AsyncSession, tier: str, today: str
    ) -> QuotaUsage:
        """Get existing quota record or create a new one for today."""
        result = await session.execute(
            select(QuotaUsage).where(
                QuotaUsage.tier == tier,
                QuotaUsage.date_str == today
            )
        )
        record = result.scalar_one_or_none()
        if record is None:
            record = QuotaUsage(
                tier=tier,
                tokens_used=0,
                call_count=0,
                date_str=today,
                last_updated=now_ist_naive()
            )
            session.add(record)
            await session.flush()
        return record

    async def can_use(self, tier: str) -> bool:
        """Return True if the tier has remaining quota for today."""
        quota_limit = _TIER_QUOTAS.get(tier, 0)
        today = self._today_str()

        try:
            async with self._session_factory() as session:
                record = await self._get_or_create_record(session, tier, today)
                remaining = quota_limit - record.call_count
                await session.commit()
                logger.debug(
                    "Quota check: tier=%s calls=%d limit=%d remaining=%d",
                    tier, record.call_count, quota_limit, remaining
                )
                return remaining > 0
        except Exception as e:
            logger.error("Quota check error for tier=%s: %s", tier, str(e))
            return False

    async def record_use(self, tier: str, tokens_used: int, count_call: bool = True):
        """
        Record a successful API call and its token usage.

        Args:
            tier:        LLM tier name ("gemini", "ollama", etc.)
            tokens_used: Token count from the response.
            count_call:  Whether to increment call_count. Set to False when
                         try_use() was already called for this invocation —
                         try_use() pre-increments atomically, so calling
                         record_use() with count_call=True would double-count.
                         Default True preserves backward compatibility for
                         callers that use record_use() without try_use().

        IMPORTANT: The router must use either try_use()+record_use(count_call=False)
        OR record_use(count_call=True) alone — never both with count_call=True.
        Mixing them burns 2 quota units per call and is the source of the
        19/19 exhaustion observed when only 16 tickers were processed.
        """
        today = self._today_str()
        try:
            async with self._session_factory() as session:
                record = await self._get_or_create_record(session, tier, today)
                record.tokens_used += tokens_used
                if count_call:
                    record.call_count += 1
                record.last_updated = now_ist_naive()
                await session.commit()
                logger.debug(
                    "Quota recorded: tier=%s call_count=%d total_tokens=%d count_call=%s",
                    tier, record.call_count, record.tokens_used, count_call
                )
        except Exception as e:
            logger.error("Quota record error for tier=%s: %s", tier, str(e))


    async def try_use(self, tier: str) -> bool:
        """
        Atomically check quota and increment if available.
        Returns True if usage was granted, False if quota exhausted.
        Use this instead of separate can_use() + record_use() calls.
        """
        quota_limit = _TIER_QUOTAS.get(tier, 0)
        today = self._today_str()

        try:
            async with self._session_factory() as session:
                async with session.begin():
                    # Lock the row for this tier+date to prevent concurrent over-use
                    result = await session.execute(
                        select(QuotaUsage)
                        .where(
                            QuotaUsage.tier == tier,
                            QuotaUsage.date_str == today
                        )
                        .with_for_update()
                    )
                    record = result.scalar_one_or_none()

                    if record is None:
                        # First call today for this tier — create record
                        record = QuotaUsage(
                            tier=tier,
                            tokens_used=0,
                            call_count=0,
                            date_str=today,
                            last_updated=now_ist_naive()
                        )
                        session.add(record)
                        await session.flush()  # Get the row into the transaction

                    if record.call_count >= quota_limit:
                        logger.debug(
                            "Quota exhausted: tier=%s calls=%d limit=%d",
                            tier, record.call_count, quota_limit
                        )
                        return False

                    # Increment atomically within same transaction
                    record.call_count += 1
                    record.last_updated = now_ist_naive()
                    # Note: tokens_used updated separately via record_use() after actual call
                    logger.debug(
                        "Quota granted: tier=%s call_count=%d limit=%d",
                        tier, record.call_count, quota_limit
                    )
                    return True

        except Exception as e:
            logger.error("Atomic quota check failed for tier=%s: %s", tier, str(e))
            return False  # Deny on error — safer than allowing unlimited calls

    async def get_status(self) -> dict:
        """Return current quota status for all tiers."""
        today = self._today_str()
        status = {}
        try:
            async with self._session_factory() as session:
                for tier, quota_limit in _TIER_QUOTAS.items():
                    record = await self._get_or_create_record(session, tier, today)
                    status[tier] = {
                        "calls_used": record.call_count,
                        "calls_limit": quota_limit,
                        "calls_remaining": max(0, quota_limit - record.call_count),
                        "tokens_used": record.tokens_used,
                        "pct_used": round(record.call_count / quota_limit * 100, 1)
                        if quota_limit < 9999999 else 0.0
                    }
                await session.commit()
        except Exception as e:
            logger.error("Quota status error: %s", str(e))
        return status

    async def reset_daily(self):
        """Reset all quota counters for a new day. Called at 00:01 by scheduler."""
        logger.info("Resetting daily quota counters")
        # SQLite records are per-date — new day = new records automatically
        # Nothing to delete; old records serve as historical log
        logger.info("Daily quota reset complete (new date key active)")

    async def is_near_limit(self, tier: str, threshold_pct: float = 0.80) -> bool:
        """Return True if tier has used more than threshold_pct of daily quota."""
        today = self._today_str()
        quota_limit = _TIER_QUOTAS.get(tier, 1)
        if quota_limit >= 9999999:
            return False
        try:
            async with self._session_factory() as session:
                record = await self._get_or_create_record(session, tier, today)
                pct = record.call_count / quota_limit
                await session.commit()
                return pct >= threshold_pct
        except Exception as e:
            logger.error("Quota near-limit check error: %s", str(e))
            return False


    async def get_call_count(self, tier: str) -> int:
        """Return today's call count for the given tier. Returns 0 on any error."""
        try:
            date_str = today_ist().strftime("%Y-%m-%d")
            async with self._session_factory() as session:
                result = await session.execute(
                    select(QuotaUsage).where(
                        QuotaUsage.tier == tier,
                        QuotaUsage.date_str == date_str,
                    )
                )
                record = result.scalar_one_or_none()
                return record.call_count if record else 0
        except Exception as e:
            logger.error("get_call_count failed for tier=%s: %s", tier, str(e))
            return 0