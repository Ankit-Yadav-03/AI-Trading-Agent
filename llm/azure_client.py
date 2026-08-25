"""
llm/azure_client.py — Async client for Azure OpenAI (Tier 3).
Escalation only: live position re-evaluation, time-sensitive events.
Every call is logged with escalation reason. Most expensive tier.
"""
import json
import logging
import time

import httpx

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 60
_API_VERSION = "2024-02-15-preview"


class AzureClient:
    """
    Async client for Azure OpenAI.
    Tier 3: escalation only. Every call must be logged with reason.
    """

    def __init__(self, api_key: str, endpoint: str, deployment: str):
        self._api_key = api_key
        self._endpoint = endpoint.rstrip("/")
        self._deployment = deployment
        logger.info(
            "AzureClient initialized: endpoint=%s deployment=%s",
            endpoint, deployment
        )

    async def complete(
        self,
        prompt: str,
        system: str = "",
        task_type: str = "escalation",
        escalation_reason: str = "not specified"
    ) -> tuple:
        """
        Send a completion request to Azure OpenAI.
        Returns (response_text, tokens_used).
        escalation_reason is mandatory — logged for every Tier 3 call.
        """
        if not self._api_key or not self._endpoint:
            raise RuntimeError("AZURE_OPENAI_KEY or AZURE_OPENAI_ENDPOINT not configured")

        # Log escalation before making the call
        logger.warning(
            "TIER 3 ESCALATION: task=%s reason='%s' deployment=%s",
            task_type, escalation_reason, self._deployment
        )

        url = (
            f"{self._endpoint}/openai/deployments/{self._deployment}"
            f"/chat/completions?api-version={_API_VERSION}"
        )
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json"
        }

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 4096,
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

            logger.warning(
                "TIER 3 COMPLETE: task=%s reason='%s' tokens=%d latency=%.0fms",
                task_type, escalation_reason, tokens, latency
            )
            return text, tokens

        except httpx.HTTPStatusError as e:
            latency = (time.monotonic() - start) * 1000
            logger.error(
                "Azure HTTP error: status=%d task=%s latency=%.0fms body=%s",
                e.response.status_code, task_type, latency,
                e.response.text[:500]
            )
            raise
        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            logger.error(
                "Azure error: task=%s latency=%.0fms error=%s",
                task_type, latency, str(e)
            )
            raise
