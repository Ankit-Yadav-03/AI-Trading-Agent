"""
llm/ollama_client.py — Async Ollama client with task-based model routing.

Task → model routing (all local, no cloud):
  technical_analysis   → qwen2.5:7b  (better at structured numerical reasoning)
  fundamental_analysis → qwen2.5:7b  (better at data comprehension)
  macro_analysis       → llama3.1:8b (better at contextual/narrative reasoning)
  review               → llama3.1:8b (better at nuanced evaluation)
  orchestrator         → llama3.1:8b (synthesis task)
  fallback             → qwen2.5:7b  (default when no mapping found)

Sequential lock enforced — one Ollama call at a time.
RTX 3050 6GB: never run two calls simultaneously.
"""
import asyncio
import logging
import time

import httpx

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 180
_RETRY_AFTER_SECONDS = 5


class OllamaClient:
    """
    Async HTTP client for Ollama local inference.
    Sequential lock MUST be passed in from main.py.
    Task-specific model routing built in — no cloud dependencies.
    """

    def __init__(
        self,
        base_url: str,
        fallback_model: str,
        lock: asyncio.Lock,
        model_technical: str = "",
        model_fundamental: str = "",
        model_macro: str = "",
        model_review: str = "",
        model_orchestrator: str = "",
        primary_model: str = "",   # legacy compat — ignored
    ):
        self._base_url = base_url.rstrip("/")
        self._fallback_model = fallback_model
        self._lock = lock

        self._model_map = {
            "technical_analysis":   model_technical   or fallback_model,
            "fundamental_analysis": model_fundamental or fallback_model,
            "macro_analysis":       model_macro       or fallback_model,
            "review":               model_review      or fallback_model,
            "orchestrator":         model_orchestrator or model_review or fallback_model,
        }

        logger.info(
            "OllamaClient initialized: base=%s routing=%s fallback=%s",
            base_url,
            {k: v for k, v in self._model_map.items()},
            fallback_model
        )

    async def _call_ollama(self, model: str, prompt: str, task_type: str, system: str = "") -> tuple:
        """Single HTTP call to Ollama. Must be called with lock held."""
        url = f"{self._base_url}/api/generate"
        _TASK_CTX = {
            "technical_analysis":   4096,
            "fundamental_analysis": 4096,
            "macro_analysis":       4096,
            "orchestrator":         6144,
            "reversal_review":      2048,
            "review":               4096,
        }

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 2048,
                "num_ctx": _TASK_CTX.get(task_type, 4096),  # task-specific context
            }
        }
        if system:
            payload["system"] = system

        start = time.monotonic()
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            text = data.get("response", "")
            latency = (time.monotonic() - start) * 1000
            tokens = data.get("eval_count", 0)
            logger.info(
                "Ollama call: model=%s tokens=%d latency=%.0fms",
                model, tokens, latency
            )
            return text, tokens

    async def complete(
        self,
        prompt: str,
        system: str = "",
        task_type: str = "unknown"
    ) -> tuple:
        """
        Execute a prompt through Ollama with sequential lock.
        Routes to task-specific model. Returns (response_text, tokens_used).
        Retries once on failure, then tries fallback model.
        """
        model = self._model_map.get(task_type, self._fallback_model)

        async with self._lock:
            start_total = time.monotonic()
            logger.info("Ollama starting: task=%s model=%s", task_type, model)

            # Attempt 1
            try:
                text, tokens = await self._call_ollama(model, prompt, task_type, system)
                latency = (time.monotonic() - start_total) * 1000
                logger.info(
                    "Ollama success: task=%s model=%s tokens=%d latency=%.0fms",
                    task_type, model, tokens, latency
                )
                return text, tokens
            except Exception as e:
                logger.warning(
                    "Ollama attempt 1 failed: task=%s model=%s error=%s — retrying in %ds",
                    task_type, model, str(e), _RETRY_AFTER_SECONDS
                )

            await asyncio.sleep(_RETRY_AFTER_SECONDS)

            # Attempt 2 — same model
            try:
                text, tokens = await self._call_ollama(model, prompt, task_type, system)
                latency = (time.monotonic() - start_total) * 1000
                logger.info(
                    "Ollama success (retry): task=%s model=%s tokens=%d latency=%.0fms",
                    task_type, model, tokens, latency
                )
                return text, tokens
            except Exception as e:
                logger.warning(
                    "Ollama attempt 2 failed: task=%s model=%s error=%s — trying fallback",
                    task_type, model, str(e)
                )

            # Fallback model
            if model == self._fallback_model:
                raise RuntimeError(
                    f"Ollama failed after 2 attempts, no separate fallback: "
                    f"task={task_type} model={model}"
                )

            try:
                text, tokens = await self._call_ollama(
                    self._fallback_model, prompt, task_type, system
                )
                latency = (time.monotonic() - start_total) * 1000
                logger.info(
                    "Ollama success (fallback): task=%s fallback=%s tokens=%d latency=%.0fms",
                    task_type, self._fallback_model, tokens, latency
                )
                return text, tokens
            except Exception as e:
                logger.error(
                    "Ollama all attempts exhausted: task=%s model=%s fallback=%s error=%s",
                    task_type, model, self._fallback_model, str(e)
                )
                raise RuntimeError(
                    f"All Ollama attempts failed: task={task_type} "
                    f"model={model} fallback={self._fallback_model}: {str(e)}"
                )

    async def health_check(self) -> bool:
        """Check if Ollama server is reachable."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self._base_url}/api/tags")
                return response.status_code == 200
        except Exception as e:
            logger.error("Ollama health check failed: %s", str(e))
            return False