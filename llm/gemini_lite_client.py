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

logger = logging.getLogger(__name__)

_GEMINI_LITE_MODEL = "gemini-3.5-flash-lite"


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

    def _call_gemini_lite_sync(self, prompt: str, system: str) -> tuple:
        """
        Synchronous google-genai SDK call.
        Wrapped in asyncio.to_thread() by the caller.
        """
        from google.genai import types

        # Combine system and user prompt — same pattern as GeminiClient
        if system:
            full_contents = f"{system}\n\n{prompt}"
        else:
            full_contents = prompt

        response = self._client.models.generate_content(
            model=_GEMINI_LITE_MODEL,
            contents=full_contents,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(
                    thinking_level="medium"
                ),
                temperature=0.1,
                max_output_tokens=2048,
            )
        )

        text = response.text or ""
        tokens = 0
        if response.usage_metadata:
            tokens = response.usage_metadata.total_token_count or 0

        return text, tokens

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
            text, tokens = await asyncio.to_thread(
                self._call_gemini_lite_sync, prompt, system
            )
            latency = (time.monotonic() - start) * 1000
            logger.info(
                "GeminiLite call: model=%s task=%s tokens=%d latency=%.0fms",
                _GEMINI_LITE_MODEL, task_type, tokens, latency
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