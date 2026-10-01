"""
llm/gemma_client.py — Async client for Gemma 4 31B via Google AI Studio API.

Model: gemma-4-31b-it (instruction-tuned, free tier)
Free tier limits (verified aistudio.google.com, Oct 2026):
  RPM: 30   RPD: 14,400   TPM: 16,000

Used for: technical_analysis, fundamental_analysis, macro_analysis
Rationale: 14,400 RPD vs Gemini's 20 RPD — effectively unlimited for analysis
tasks. Parallel calls possible (no local GPU contention). Avg ~321 tokens/call
means 3 parallel analysis calls = ~963 tokens, well within 16K TPM.

Fallback: Ollama (handled in router, not here)

API: Google Generative Language REST API — same key as Gemini (GEMINI_API_KEY).
Uses generateContent endpoint with Gemma model string.
"""
import logging
import time

import httpx

from config import settings

logger = logging.getLogger(__name__)

_GEMMA_MODEL       = "gemma-4-31b-it"
_API_BASE          = "https://generativelanguage.googleapis.com/v1beta/models"
_TIMEOUT_SECONDS   = 60
_MAX_OUTPUT_TOKENS = 2048


class GemmaClient:
    """
    Async HTTP client for Gemma 4 31B via Google AI Studio REST API.

    Uses the same GEMINI_API_KEY as GeminiClient — no additional credentials.
    Does NOT use the google-generativeai SDK to avoid coupling model versions.
    Direct REST calls allow explicit model string control.
    """

    def __init__(self, api_key: str):
        self._api_key  = api_key
        self._available = bool(api_key and api_key.strip())

        if self._available:
            logger.info(
                "GemmaClient initialized: model=%s available=True",
                _GEMMA_MODEL
            )
        else:
            logger.warning(
                "GemmaClient initialized: GEMINI_API_KEY missing — "
                "Gemma 4 unavailable, analysis tasks will fall back to Ollama"
            )

    async def complete(
        self,
        prompt: str,
        system: str = "",
        task_type: str = "unknown",
    ) -> tuple[str, int]:
        """
        Send a prompt to Gemma 4 31B and return (response_text, tokens_used).

        Args:
            prompt:    User-turn content.
            system:    System instruction (injected as system_instruction field).
            task_type: Logging label only — Gemma uses one model for all tasks.

        Returns:
            (text, total_tokens) where total_tokens = input + output tokens.

        Raises:
            RuntimeError if the API call fails — caller (router) handles fallback.
        """
        if not self._available:
            raise RuntimeError("GemmaClient: API key not configured")

        url = (
            f"{_API_BASE}/{_GEMMA_MODEL}:generateContent"
            f"?key={self._api_key}"
        )

        payload: dict = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "temperature":     0.1,
                "maxOutputTokens": _MAX_OUTPUT_TOKENS,
                "topP":            0.9,
            }
        }

        # System instruction — Gemma supports this as a top-level field
        if system:
            payload["system_instruction"] = {
                "parts": [{"text": system}]
            }

        start = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
                response = await client.post(url, json=payload)

                if response.status_code == 429:
                    raise RuntimeError(
                        f"Gemma 429 rate limit: task={task_type} — "
                        f"RPM or TPM exceeded"
                    )

                if response.status_code != 200:
                    raise RuntimeError(
                        f"Gemma API error {response.status_code}: "
                        f"task={task_type} body={response.text[:200]}"
                    )

                data = response.json()

                # Extract text from response
                candidates = data.get("candidates", [])
                if not candidates:
                    raise RuntimeError(
                        f"Gemma returned no candidates: task={task_type} "
                        f"response={data}"
                    )

                content = candidates[0].get("content", {})
                parts   = content.get("parts", [])
                if not parts:
                    raise RuntimeError(
                        f"Gemma returned empty parts: task={task_type}"
                    )

                text = parts[0].get("text", "")
                if not text:
                    raise RuntimeError(
                        f"Gemma returned empty text: task={task_type}"
                    )

                # Token usage
                usage        = data.get("usageMetadata", {})
                input_tokens = usage.get("promptTokenCount", 0)
                output_tokens = usage.get("candidatesTokenCount", 0)
                total_tokens  = input_tokens + output_tokens

                latency_ms = (time.monotonic() - start) * 1000
                logger.info(
                    "Gemma call: task=%s model=%s tokens=%d(in=%d out=%d) "
                    "latency=%.0fms",
                    task_type, _GEMMA_MODEL,
                    total_tokens, input_tokens, output_tokens,
                    latency_ms
                )

                return text, total_tokens

        except RuntimeError:
            raise
        except Exception as e:
            latency_ms = (time.monotonic() - start) * 1000
            raise RuntimeError(
                f"Gemma request failed: task={task_type} "
                f"latency=%.0fms error={str(e)}" % latency_ms
            )

    async def health_check(self) -> bool:
        """Check if Gemma API is reachable with current key."""
        if not self._available:
            return False
        try:
            url = (
                f"{_API_BASE}/{_GEMMA_MODEL}:generateContent"
                f"?key={self._api_key}"
            )
            payload = {
                "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                "generationConfig": {"maxOutputTokens": 1}
            }
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.post(url, json=payload)
                return response.status_code in (200, 429)
        except Exception as e:
            logger.error("Gemma health check failed: %s", str(e))
            return False