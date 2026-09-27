"""
llm/router.py — LLM Router.

Routing:
  ALL tasks          → Ollama (local, zero cost, no quota)
  "orchestrator"     → Gemini 2.5 Flash (primary) → Ollama (fallback)
  "reversal_review"  → Gemini 2.5 Flash (primary) → Ollama (fallback)
  ESCALATION tasks   → Azure → Ollama fallback

Gemini 2.5 Flash free tier limits (verified ai.google.dev, Aug 2026):
  RPM: 5   RPD: 20   TPM: 250,000
  RPD resets at midnight Pacific time (13:30 IST next day).

Gemini is used for orchestrator synthesis and reversal review only —
the two tasks where reasoning quality directly affects capital decisions.
All other tasks stay on local Ollama (qwen3:8b) to preserve Gemini RPD.

Fallback chain:
  Gemini 429 / unavailable → Ollama
  Azure unavailable        → Ollama
"""
import logging
from enum import Enum

from llm.ollama_client import OllamaClient
from llm.gemini_client import GeminiClient
from llm.azure_client import AzureClient
from llm.quota_manager import QuotaManager

logger = logging.getLogger(__name__)

# Gemini RPD budget is read from settings.GEMINI_DAILY_QUOTA — single source of truth.
# Do NOT hardcode a separate budget here. The quota_manager uses the same setting.
# Historical note: a hardcoded _GEMINI_RPD_BUDGET=19 here diverged from settings
# silently — whichever was smaller fired first, making the effective limit
# unpredictable. Removed in favour of settings-driven limit throughout.


class TaskType(str, Enum):
    LOCAL      = "local"       # Ollama only
    GEMINI     = "gemini"      # Gemini primary, Ollama fallback
    ESCALATION = "escalation"  # Azure primary, Ollama fallback


ROUTING_MAP = {
    "technical_analysis":   TaskType.LOCAL,
    "fundamental_analysis": TaskType.LOCAL,
    "macro_analysis":       TaskType.LOCAL,
    "review":               TaskType.LOCAL,
    "orchestrator":         TaskType.GEMINI,      # thesis synthesis
    "reversal_review":      TaskType.GEMINI,      # exit decision on live positions
    "live_position_reeval": TaskType.ESCALATION,
    "monthly_review":       TaskType.ESCALATION,
}


class LLMRouter:
    """
    Routes LLM calls based on task type.
    Gemini used for high-stakes reasoning tasks only.
    Azure used for explicit escalation tasks only.
    All others handled locally by Ollama.
    """

    def __init__(
        self,
        ollama_client: OllamaClient,
        nvidia_client=None,           # accepted, not used
        gemini_client: GeminiClient = None,
        azure_client: AzureClient = None,
        quota_manager: QuotaManager = None,
    ):
        self._ollama  = ollama_client
        self._gemini  = gemini_client
        self._azure   = azure_client
        self._quota   = quota_manager

        logger.info(
            "LLMRouter initialized — Ollama: always, "
            "Gemini: %s (orchestrator + reversal_review), "
            "Azure: %s (escalation only)",
            "enabled" if (gemini_client and gemini_client._available) else "disabled",
            "enabled" if azure_client else "disabled",
        )

    def _get_task_type(self, task: str) -> TaskType:
        return ROUTING_MAP.get(task, TaskType.LOCAL)

    async def complete(
        self,
        prompt: str,
        system: str = "",
        task: str = "unknown",
        escalation_reason: str = "",
        has_open_positions: bool = False,
    ) -> tuple:
        """
        Route a completion request.
        Returns (response_text, tokens_used, tier_used).
        """
        task_type = self._get_task_type(task)

        if task_type == TaskType.LOCAL:
            return await self._route_local(prompt, system, task)
        elif task_type == TaskType.GEMINI:
            return await self._route_gemini(prompt, system, task)
        elif task_type == TaskType.ESCALATION:
            return await self._route_escalation(
                prompt, system, task,
                escalation_reason or f"Escalation task: {task}"
            )
        raise ValueError(f"Unknown task type for task: {task}")

    async def _route_gemini(self, prompt: str, system: str, task: str) -> tuple:
        """
        Route to Gemini 2.5 Flash.

        Pre-call checks (in order):
          1. Gemini client available (API key configured, SDK installed)
          2. RPD budget not exhausted — checked atomically via quota_manager.try_use()
             which checks-and-increments in a single transaction. This prevents
             concurrent cycles (T1.7 not yet fixed) from both passing the check
             and both burning quota. try_use() also means record_use() must be
             called with count_call=False to avoid double-counting.

        On any failure — 429, network error, parse error, quota exceeded —
        falls back to Ollama immediately. Never raises to caller.
        """
        gemini_ok = (
            self._gemini is not None
            and self._gemini._available
        )

        if not gemini_ok:
            logger.info(
                "Gemini unavailable for task=%s — routing to Ollama", task
            )
            return await self._route_local(prompt, system, task)

        # Atomic quota check-and-increment.
        # try_use() returns False if quota exhausted — we fall back immediately.
        # If True, the call_count is already incremented — record_use() below
        # must use count_call=False to record only tokens, not increment again.
        if self._quota:
            quota_granted = await self._quota.try_use("gemini")
            if not quota_granted:
                gemini_calls_today = await self._quota.get_call_count("gemini")
                gemini_limit = await self._quota.get_status()
                gemini_limit_val = gemini_limit.get("gemini", {}).get("calls_limit", "?")
                logger.warning(
                    "Gemini RPD budget exhausted (%d/%s calls today) "
                    "for task=%s — falling back to Ollama",
                    gemini_calls_today, gemini_limit_val, task
                )
                return await self._route_local(prompt, system, task)

        try:
            text, tokens = await self._gemini.complete(
                prompt, system, task_type=task
            )
            if self._quota:
                # count_call=False: try_use() already incremented call_count above.
                # record_use() here only records token usage.
                await self._quota.record_use("gemini", tokens, count_call=False)
            logger.info(
                "LLM routed: task=%s tier=gemini tokens=%d",
                task, tokens
            )
            return text, tokens, "gemini"

        except Exception as e:
            # Gemini call failed AFTER quota was already decremented by try_use().
            # We do NOT restore the quota unit — the RPD slot is consumed by the
            # attempt regardless of whether we got a valid response. This is
            # consistent with how Gemini's API counts rate limits.
            err_str = str(e).lower()
            if "429" in err_str or "quota" in err_str or "exhausted" in err_str:
                logger.warning(
                    "Gemini 429/quota error for task=%s — falling back to Ollama. "
                    "Error: %s",
                    task, str(e)
                )
            else:
                logger.error(
                    "Gemini error for task=%s — falling back to Ollama. "
                    "Error: %s",
                    task, str(e)
                )
            return await self._route_local(prompt, system, task)

    async def _route_local(self, prompt: str, system: str, task: str) -> tuple:
        """Route to local Ollama. Task-specific model selected inside OllamaClient."""
        try:
            text, tokens = await self._ollama.complete(
                prompt, system, task_type=task
            )
            if self._quota:
                await self._quota.record_use("ollama", tokens)
            logger.info(
                "LLM routed: task=%s tier=ollama tokens=%d", task, tokens
            )
            return text, tokens, "ollama"
        except Exception as e:
            logger.error("Ollama failed for task=%s: %s", task, str(e))
            raise RuntimeError(f"Local LLM failed for {task}: {str(e)}")

    async def _route_escalation(
        self,
        prompt: str,
        system: str,
        task: str,
        escalation_reason: str,
    ) -> tuple:
        """
        Route to Azure for explicit escalation tasks.
        Falls back to Ollama if Azure not configured or quota exhausted.
        """
        if self._azure and self._quota:
            if await self._quota.can_use("azure"):
                try:
                    text, tokens = await self._azure.complete(
                        prompt, system,
                        task_type=task,
                        escalation_reason=escalation_reason,
                    )
                    await self._quota.record_use("azure", tokens)
                    logger.warning(
                        "LLM routed: task=%s tier=azure "
                        "escalation_reason=%s tokens=%d",
                        task, escalation_reason, tokens
                    )
                    return text, tokens, "azure"
                except Exception as e:
                    logger.error(
                        "Azure escalation failed for task=%s: %s "
                        "— falling back to Ollama",
                        task, str(e)
                    )
            else:
                logger.warning(
                    "Azure quota exhausted for escalation task=%s "
                    "— falling back to Ollama",
                    task
                )

        logger.warning(
            "Escalation task=%s handled by Ollama "
            "(Azure unavailable/unconfigured)",
            task
        )
        return await self._route_local(prompt, system, task)