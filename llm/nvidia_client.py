"""
llm/nvidia_client.py — Async client for NVIDIA NIM API (Tier 2a).
Used for heavy reasoning tasks: thesis generation.
Quota-gated — never called if daily quota exhausted.
"""
import json
import logging
import time
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 120
_DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"


class NvidiaClient:
    """
    Async client for NVIDIA NIM API.
    Uses OpenAI-compatible chat completions endpoint.
    """

    def __init__(self, api_key: str, base_url: str):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = _DEFAULT_MODEL
        logger.info("NvidiaClient initialized: base=%s model=%s", base_url, self._model)

    async def complete(self, prompt: str, system: str = "", task_type: str = "unknown") -> tuple:
        """
        Send a completion request to NVIDIA NIM.
        Returns (response_text, tokens_used).
        """
        if not self._api_key:
            raise RuntimeError("NVIDIA_API_KEY not configured")

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json"
        }
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 4096,
            "stream": False
        }

        start = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()

            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            tokens = usage.get("total_tokens", 0)
            latency = (time.monotonic() - start) * 1000

            logger.info(
                "NVIDIA NIM call: model=%s task=%s tokens=%d latency=%.0fms",
                self._model, task_type, tokens, latency
            )
            return text, tokens

        except httpx.HTTPStatusError as e:
            latency = (time.monotonic() - start) * 1000
            logger.error(
                "NVIDIA NIM HTTP error: status=%d task=%s latency=%.0fms body=%s",
                e.response.status_code, task_type, latency,
                e.response.text[:500]
            )
            raise
        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            logger.error(
                "NVIDIA NIM error: task=%s latency=%.0fms error=%s",
                task_type, latency, str(e)
            )
            raise
