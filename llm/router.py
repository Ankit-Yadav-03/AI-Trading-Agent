"""
llm/router.py — LLM Router.

Routing:
  technical_analysis   → Gemma 4 31B (primary) → Ollama (fallback)
  fundamental_analysis → Gemma 4 31B (primary) → Ollama (fallback)
  macro_analysis       → Gemma 4 31B (primary) → Ollama (fallback)
  review               → Gemma 4 31B (primary) → Ollama (fallback)
  orchestrator         → Gemini 3.8 Flash (primary) → Ollama (fallback)
  reversal_review      → Gemini 3.8 Flash (primary) → Ollama (fallback)
  ESCALATION tasks     → Azure → Ollama fallback

Gemini 3.8 Flash free tier limits (verified aistudio.google.com, Oct 2026):
  RPM: 5   RPD: 20   TPM: 250,000
  Used for high-stakes reasoning only: orchestrator synthesis, reversal review.

Gemma 4 31B free tier limits (verified aistudio.google.com, Oct 2026):
  RPM: 30   RPD: 14,400   TPM: 16,000
  Used for all analysis agents. Avg ~321 tokens/call = ~3% of RPD budget/day.
  3 parallel calls per ticker possible — no local GPU contention.
  Per-ticker latency: ~3-5s vs ~90s on Ollama sequential.
  Expected cycle time: ~80s vs ~24min.

Fallback chain:
  Gemma 429 / unavailable  → Ollama
  Gemini 429 / unavailable → Ollama
  Azure unavailable        → Ollama

Quota: all budgets driven by settings — no hardcoded limits here.
"""
import logging
from enum import Enum

from llm.ollama_client import OllamaClient
from llm.gemini_client import GeminiClient
from llm.gemma_client import GemmaClient
from llm.azure_client import AzureClient
from llm.quota_manager import QuotaManager

logger = logging.getLogger(__name__)


class TaskType(str, Enum):
    LOCAL      = "local"       # Ollama only (fallback/legacy)
    GEMMA      = "gemma"       # Gemma 4 31B primary, Ollama fallback
    GEMINI     = "gemini"      # Gemini 3.8 Flash primary, Ollama fallback
    ESCALATION = "escalation"  # Azure primary, Ollama fallback


ROUTING_MAP = {
    "technical_analysis":   TaskType.GEMMA,       # analysis — high RPD, parallel-safe
    "fundamental_analysis": TaskType.GEMMA,       # analysis — high RPD, parallel-safe
    "macro_analysis":       TaskType.GEMMA,       # analysis — high RPD, parallel-safe
    "review":               TaskType.GEMMA,       # internal review — same tier
    "orchestrator":         TaskType.GEMINI,      # thesis synthesis — best reasoning
    "reversal_review":      TaskType.GEMINI,      # exit decision — best reasoning
    "live_position_reeval": TaskType.ESCALATION,
    "monthly_review":       TaskType.ESCALATION,
}


class LLMRouter:
    """
    Routes LLM calls based on task type.

    Gemma 4 31B: analysis agents (technical, fundamental, macro).
      High RPD (14,400/day) allows parallel calls per ticker.
      Falls back to Ollama on 429 or unavailability.

    Gemini 3.8 Flash: orchestrator and reversal_review.
      Lower RPD (20/day) but strongest reasoning quality.
      Falls back to Ollama on quota exhaustion.

    Ollama: local fallback for all API tiers.
      RTX 3050 — sequential lock enforced inside OllamaClient.
      Never fails silently — raises RuntimeError if all attempts exhausted.

    Azure: explicit escalation tasks only (live_position_reeval, monthly_review).
    """

    def __init__(
        self,
        ollama_client: OllamaClient,
        nvidia_client=None,               # accepted, not used
        gemini_client: GeminiClient = None,
        gemma_client: GemmaClient = None,
        azure_client: AzureClient = None,
        quota_manager: QuotaManager = None,
    ):
        self._ollama  = ollama_client
        self._gemini  = gemini_client
        self._gemma   = gemma_client
        self._azure   = azure_client
        self._quota   = quota_manager

        logger.info(
            "LLMRouter initialized — "
            "Gemma: %s (analysis agents), "
            "Gemini: %s (orchestrator + reversal_review), "
            "Ollama: always (fallback), "
            "Azure: %s (escalation only)",
            "enabled" if (gemma_client and gemma_client._available) else "disabled",
            "enabled" if (gemini_client and gemini_client._available) else "disabled",
            "enabled" if azure_client else "disabled",
        )

    def _get_task_type(self, task: str) -> TaskType:
        return ROUTING_MAP.get(task, TaskType.GEMMA)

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

        if task_type == TaskType.GEMMA:
            return await self._route_gemma(prompt, system, task)
        elif task_type == TaskType.GEMINI:
            return await self._route_gemini(prompt, system, task)
        elif task_type == TaskType.LOCAL:
            return await self._route_local(prompt, system, task)
        elif task_type == TaskType.ESCALATION:
            return await self._route_escalation(
                prompt, system, task,
                escalation_reason or f"Escalation task: {task}"
            )
        raise ValueError(f"Unknown task type for task: {task}")

    # ── Gemma 4 31B — analysis agents ────────────────────────────────────────

    async def _route_gemma(self, prompt: str, system: str, task: str) -> tuple:
        """
        Route to Gemma 4 31B for analysis tasks.

        No quota pre-check via try_use() — RPD is 14,400/day vs ~384 calls/day
        actual usage (3 agents × 16 tickers × 8 cycles). Quota tracking is
        still recorded via record_use() for observability and alerting, but
        budget enforcement is not applied: exhausting 14,400 RPD would require
        37× normal usage, indicating a runaway loop that circuit-breakers would
        catch first.

        On 429 (RPM spike from parallel calls) or any error: fall back to Ollama.
        """
        gemma_ok = (
            self._gemma is not None
            and self._gemma._available
        )

        if not gemma_ok:
            logger.info(
                "Gemma unavailable for task=%s — routing to Ollama", task
            )
            return await self._route_local(prompt, system, task)

        try:
            text, tokens = await self._gemma.complete(
                prompt, system, task_type=task
            )
            if self._quota:
                await self._quota.record_use("gemma", tokens)
            logger.info(
                "LLM routed: task=%s tier=gemma tokens=%d", task, tokens
            )
            return text, tokens, "gemma"

        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "rpm" in err_str:
                logger.warning(
                    "Gemma 429/RPM spike for task=%s — falling back to Ollama. "
                    "Error: %s",
                    task, str(e)
                )
            else:
                logger.error(
                    "Gemma error for task=%s — falling back to Ollama. "
                    "Error: %s",
                    task, str(e)
                )
            return await self._route_local(prompt, system, task)

    # ── Gemini 3.8 Flash — orchestrator + reversal_review ────────────────────

    async def _route_gemini(self, prompt: str, system: str, task: str) -> tuple:
        """
        Route to Gemini 3.8 Flash for high-stakes reasoning tasks.

        Atomic quota check via try_use() — RPD is 20/day, every call counts.
        try_use() checks-and-increments in a single DB transaction, preventing
        concurrent cycles from both passing the budget check simultaneously.
        record_use() called with count_call=False to avoid double-counting.

        On quota exhaustion or any error: fall back to Ollama.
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

        # Atomic quota check-and-increment — RPD is scarce, enforce strictly
        if self._quota:
            quota_granted = await self._quota.try_use("gemini")
            if not quota_granted:
                gemini_calls_today = await self._quota.get_call_count("gemini")
                gemini_status = await self._quota.get_status()
                gemini_limit  = gemini_status.get("gemini", {}).get("calls_limit", "?")
                logger.warning(
                    "Gemini RPD budget exhausted (%d/%s calls today) "
                    "for task=%s — falling back to Ollama",
                    gemini_calls_today, gemini_limit, task
                )
                return await self._route_local(prompt, system, task)

        try:
            text, tokens = await self._gemini.complete(
                prompt, system, task_type=task
            )
            if self._quota:
                # count_call=False: try_use() already incremented call_count.
                # record_use() here records token usage only.
                await self._quota.record_use("gemini", tokens, count_call=False)
            logger.info(
                "LLM routed: task=%s tier=gemini tokens=%d", task, tokens
            )
            return text, tokens, "gemini"

        except Exception as e:
            # Quota slot already consumed by try_use() — not restored on failure.
            # RPD slots are consumed by the attempt, consistent with API behaviour.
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

    # ── Ollama — local fallback ───────────────────────────────────────────────

    async def _route_local(self, prompt: str, system: str, task: str) -> tuple:
        """
        Route to local Ollama. Task-specific model selected inside OllamaClient.
        This is the universal fallback — called when any API tier fails or is
        unavailable. Never raises to caller unless Ollama itself is down.
        """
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

    # ── Azure — explicit escalation ───────────────────────────────────────────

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