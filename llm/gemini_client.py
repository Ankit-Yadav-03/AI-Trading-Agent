"""
llm/gemini_client.py — Async client for Google Gemini 3.8 Flash (Tier 2b).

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

from config import settings
from llm.genai_response import parse_response

logger = logging.getLogger(__name__)

_GEMINI_MODEL = "gemini-3.8-flash"

# Tasks whose prompts demand a JSON object: the API is told to emit JSON only (no prose, no fences).
_JSON_TASKS = {"orchestrator"}


class GeminiClient:
    """
    Async client for Google Gemini 3.8 Flash using the google-genai SDK.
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

    def _call_gemini_sync(self, prompt: str, system: str, task_type: str) -> tuple:
        """
        Synchronous Gemini SDK call.
        Wrapped in asyncio.to_thread() by the caller.
        Returns (text, total_tokens, thinking_tokens, finish_reason).
        """
        from google.genai import types

        # Build contents — combine system and user prompt
        if system:
            full_contents = f"{system}\n\n{prompt}"
        else:
            full_contents = prompt

        # Gemini 3 models default to the HIGHEST thinking level when none is set. That reasoning is
        # billed against max_output_tokens and takes minutes per call, so it is set explicitly.
        config = {
            "thinking_config": types.ThinkingConfig(
                thinking_level=settings.GEMINI_THINKING_LEVEL
            ),
            "temperature": 0.1,
            "max_output_tokens": settings.GEMINI_MAX_OUTPUT_TOKENS,
        }
        if task_type in _JSON_TASKS:
            config["response_mime_type"] = "application/json"

        response = self._client.models.generate_content(
            model=_GEMINI_MODEL,
            contents=full_contents,
            config=types.GenerateContentConfig(**config),
        )
        return parse_response(response)

    async def complete(
        self,
        prompt: str,
        system: str = "",
        task_type: str = "unknown"
    ) -> tuple:
        """
        Send a completion request to Gemini 3.8 Flash.
        Returns (response_text, tokens_used).
        """
        if not self._available or self._client is None:
            raise RuntimeError(
                "GeminiClient not available. "
                "Check GEMINI_API_KEY and that google-genai is installed."
            )

        start = time.monotonic()
        try:
            text, tokens, thoughts, finish = await asyncio.to_thread(
                self._call_gemini_sync, prompt, system, task_type
            )
            latency = (time.monotonic() - start) * 1000
            logger.info(
                "Gemini call: model=%s task=%s tokens=%d thinking=%d finish=%s latency=%.0fms",
                _GEMINI_MODEL, task_type, tokens, thoughts, finish, latency
            )
            if finish == "MAX_TOKENS":
                logger.warning(
                    "Gemini output hit the token cap (task=%s thinking=%d tokens): the JSON is "
                    "likely truncated. Lower GEMINI_THINKING_LEVEL or raise GEMINI_MAX_OUTPUT_TOKENS.",
                    task_type, thoughts
                )
            return text, tokens

        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            logger.error(
                "Gemini error: task=%s latency=%.0fms error=%s",
                task_type, latency, str(e)
            )
            raise