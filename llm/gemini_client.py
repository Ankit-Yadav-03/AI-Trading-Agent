"""
llm/gemini_client.py — Async client for Google Gemini Flash 2.5 (Tier 2b).

Uses official google-genai SDK (pip install google-genai).
The old google-generativeai package is deprecated — do NOT use it.

SDK usage verified from official docs (googleapis.github.io/python-genai):
  from google import genai
  client = genai.Client(api_key=api_key)
  response = client.models.generate_content(model=..., contents=...)
  text = response.text
  tokens = response.usage_metadata.total_token_count

All SDK calls are blocking — wrapped in asyncio.to_thread().
"""
import asyncio
import logging
import time

logger = logging.getLogger(__name__)

_GEMINI_MODEL = "gemini-2.5-flash"


class GeminiClient:
    """
    Async client for Google Gemini Flash 2.5 using the google-genai SDK.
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

        logger.info("GeminiClient initialized: model=%s available=%s", _GEMINI_MODEL, self._available)

    def _call_gemini_sync(self, prompt: str, system: str) -> tuple:
        """
        Synchronous Gemini SDK call.
        Wrapped in asyncio.to_thread() by the caller.
        """
        from google.genai import types

        # Build contents — combine system and user prompt
        if system:
            full_contents = f"{system}\n\n{prompt}"
        else:
            full_contents = prompt

        response = self._client.models.generate_content(
            model=_GEMINI_MODEL,
            contents=full_contents,
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=4096,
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
        task_type: str = "unknown"
    ) -> tuple:
        """
        Send a completion request to Gemini Flash 2.5.
        Returns (response_text, tokens_used).
        """
        if not self._available or self._client is None:
            raise RuntimeError(
                "GeminiClient not available. "
                "Check GEMINI_API_KEY and that google-genai is installed."
            )

        start = time.monotonic()
        try:
            text, tokens = await asyncio.to_thread(
                self._call_gemini_sync, prompt, system
            )
            latency = (time.monotonic() - start) * 1000
            logger.info(
                "Gemini call: model=%s task=%s tokens=%d latency=%.0fms",
                _GEMINI_MODEL, task_type, tokens, latency
            )
            return text, tokens

        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            logger.error(
                "Gemini error: task=%s latency=%.0fms error=%s",
                task_type, latency, str(e)
            )
            raise
