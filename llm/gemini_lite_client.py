"""
llm/gemini_lite_client.py — Async client for Gemini 3.5 Flash Lite (analysis agents) via google-genai SDK.

Model: gemini-3.5-flash-lite (free tier)
Free tier limits (verified aistudio.google.com, Oct 2026):
  RPM: 15   RPD: 500   TPM: 250,000

Used for: technical_analysis, fundamental_analysis, macro_analysis
Rationale: 500 RPD sufficient for analysis tasks (max ~384 calls/day).
Parallel calls safe — no local GPU contention. 250K TPM means 3 parallel
analysis calls (~963 tokens) have ample headroom.

Uses official google-genai SDK (pip install google-genai) — same package
and auth path as GeminiClient. All SDK calls are blocking, wrapped in
asyncio.to_thread(). Do NOT use the deprecated google-generativeai package.

Fallback: Ollama (handled in router, not here).
"""
import asyncio
import logging
import time

from config import settings
from llm.genai_response import parse_response

logger = logging.getLogger(__name__)

_GEMINI_LITE_MODEL = "gemini-3.5-flash-lite"

# Tasks whose prompts demand a JSON object: the API is told to emit JSON only (no prose, no fences).
_JSON_TASKS = {"technical_analysis", "fundamental_analysis", "macro_analysis"}


class GeminiLiteClient:
    """
    Async client for Gemini 3.5 Flash Lite using the google-genai SDK.
    Mirrors GeminiClient structure exactly — same SDK, same auth, different model.
    """

    def __init__(self, api_key: str):
        self._api_key = api_key
        if api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=api_key)
                self._available = True
            except ImportError:
                logger.error(
                    "google-genai package not installed. "
                    "Run: pip install google-genai"
                )
                self._client = None
                self._available = False
        else:
            self._client = None
            self._available = False

        logger.info(
            "GeminiLiteClient initialized: model=%s available=%s",
            _GEMINI_LITE_MODEL, self._available
        )

    def _call_gemini_lite_sync(self, prompt: str, system: str, task_type: str) -> tuple:
        """
        Synchronous google-genai SDK call.
        Wrapped in asyncio.to_thread() by the caller.
        Returns (text, total_tokens, thinking_tokens, finish_reason).
        """
        from google.genai import types

        # Combine system and user prompt — same pattern as GeminiClient
        if system:
            full_contents = f"{system}\n\n{prompt}"
        else:
            full_contents = prompt

        config = {
            "thinking_config": types.ThinkingConfig(
                thinking_level=settings.GEMINI_LITE_THINKING_LEVEL
            ),
            "temperature": 0.1,
            "max_output_tokens": settings.GEMINI_LITE_MAX_OUTPUT_TOKENS,
        }
        if task_type in _JSON_TASKS:
            config["response_mime_type"] = "application/json"

        response = self._client.models.generate_content(
            model=_GEMINI_LITE_MODEL,
            contents=full_contents,
            config=types.GenerateContentConfig(**config),
        )
        return parse_response(response)

    async def complete(
        self,
        prompt: str,
        system: str = "",
        task_type: str = "unknown",
    ) -> tuple[str, int]:
        """
        Send a prompt to Gemini 3.5 Flash Lite.
        Returns (response_text, tokens_used).
        Raises RuntimeError on failure — caller (router) handles fallback.
        """
        if not self._available or self._client is None:
            raise RuntimeError(
                "GeminiLiteClient not available. "
                "Check GEMINI_API_KEY and that google-genai is installed."
            )

        start = time.monotonic()
        try:
            text, tokens, thoughts, finish = await asyncio.to_thread(
                self._call_gemini_lite_sync, prompt, system, task_type
            )
            latency = (time.monotonic() - start) * 1000
            logger.info(
                "GeminiLite call: model=%s task=%s tokens=%d thinking=%d finish=%s latency=%.0fms",
                _GEMINI_LITE_MODEL, task_type, tokens, thoughts, finish, latency
            )
            if finish == "MAX_TOKENS":
                logger.warning(
                    "GeminiLite output hit the token cap (task=%s thinking=%d tokens): the JSON is "
                    "likely truncated. Lower GEMINI_LITE_THINKING_LEVEL or raise "
                    "GEMINI_LITE_MAX_OUTPUT_TOKENS.", task_type, thoughts
                )
            return text, tokens

        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            logger.error(
                "GeminiLite error: task=%s latency=%.0fms error=%s",
                task_type, latency, str(e)
            )
            raise

    async def health_check(self) -> bool:
        """Check if Gemini API is reachable with current key."""
        if not self._available or self._client is None:
            return False
        try:
            from google.genai import types
            response = await asyncio.to_thread(
                lambda: self._client.models.generate_content(
                    model=_GEMINI_LITE_MODEL,
                    contents="ping",
                    config=types.GenerateContentConfig(max_output_tokens=1)
                )
            )
            return bool(response.text is not None)
        except Exception as e:
            logger.error("GeminiLite health check failed: %s", str(e))
            return False