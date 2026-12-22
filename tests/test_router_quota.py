"""LLM router routing/fallback and SQLite-backed quota manager tests."""
from __future__ import annotations

from datetime import date

import pytest

import llm.quota_manager as qm_module
from llm.quota_manager import QuotaManager
from llm.router import LLMRouter, ROUTING_MAP, TaskType


class FakeLLM:
    def __init__(self, *, available=True, response="ok", tokens=7, error=None):
        self._available = available
        self.response = response
        self.tokens = tokens
        self.error = error
        self.calls = []

    async def complete(self, prompt, system="", task_type=None, **kwargs):
        self.calls.append({"prompt": prompt, "system": system, "task_type": task_type, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response, self.tokens


def _fix_today(monkeypatch):
    today = date.today()
    monkeypatch.setattr(qm_module, "today_ist", lambda: today)
    return today.isoformat()


def test_routing_map_matches_documented_tiers():
    assert ROUTING_MAP["technical_analysis"] == TaskType.GEMINI_LITE
    assert ROUTING_MAP["fundamental_analysis"] == TaskType.GEMINI_LITE
    assert ROUTING_MAP["macro_analysis"] == TaskType.GEMINI_LITE
    assert ROUTING_MAP["review"] == TaskType.GEMINI_LITE
    assert ROUTING_MAP["orchestrator"] == TaskType.GEMINI
    assert ROUTING_MAP["reversal_review"] == TaskType.GEMINI
    assert ROUTING_MAP["live_position_reeval"] == TaskType.ESCALATION
    assert ROUTING_MAP["monthly_review"] == TaskType.ESCALATION
    router = LLMRouter(FakeLLM())
    assert router._get_task_type("unknown_task") == TaskType.GEMINI_LITE


async def test_quota_manager_try_use_limit_record_and_status(db_engine_and_factory, monkeypatch):
    _, factory = db_engine_and_factory
    monkeypatch.setitem(qm_module._TIER_QUOTAS, "gemini", 2)
    monkeypatch.setitem(qm_module._TIER_QUOTAS, "azure", 1)
    today = _fix_today(monkeypatch)
    qm = QuotaManager(factory)

    assert await qm.can_use("gemini") is True
    assert await qm.try_use("gemini") is True
    assert await qm.try_use("gemini") is True
    assert await qm.try_use("gemini") is False  # exact limit exhausted
    assert await qm.get_call_count("gemini") == 2
    assert await qm.can_use("gemini") is False
    assert await qm.is_near_limit("gemini", 0.80) is True
    assert await qm.is_near_limit("gemini", 1.0) is True
    assert await qm.is_near_limit("ollama", 0.01) is False

    # record_use(count_call=False) records tokens only (no double count).
    await qm.record_use("gemini", 123, count_call=False)
    assert await qm.get_call_count("gemini") == 2
    status = await qm.get_status()
    assert status["gemini"]["calls_used"] == 2
    assert status["gemini"]["calls_limit"] == 2
    assert status["gemini"]["calls_remaining"] == 0
    assert status["gemini"]["tokens_used"] == 123
    assert status["gemini"]["pct_used"] == 100.0
    assert status["ollama"]["pct_used"] == 0.0

    # Legacy/default record_use increments call_count.
    await qm.record_use("azure", 50)
    assert await qm.get_call_count("azure") == 1
    assert await qm.try_use("azure") is False

    # Unknown tier has zero quota -> denied.
    assert await qm.try_use("unknown_tier") is False
    # reset_daily is intentionally a no-op (date-keyed records).
    await qm.reset_daily()
    assert await qm.get_call_count("gemini") == 2
    assert today  # deterministic fixed date used by both code paths


async def test_quota_manager_errors_are_safe(monkeypatch):
    class BrokenFactory:
        def __call__(self):
            raise RuntimeError("db down")

    _fix_today(monkeypatch)
    qm = QuotaManager(BrokenFactory())
    assert await qm.can_use("gemini") is False
    assert await qm.try_use("gemini") is False
    assert await qm.get_call_count("gemini") == 0
    assert await qm.is_near_limit("gemini") is False
    await qm.record_use("gemini", 10)  # logs, does not raise
    assert await qm.get_status() == {}


async def test_router_gemini_quota_skip_falls_back_to_ollama(db_engine_and_factory, monkeypatch):
    _, factory = db_engine_and_factory
    monkeypatch.setitem(qm_module._TIER_QUOTAS, "gemini", 1)
    _fix_today(monkeypatch)
    qm = QuotaManager(factory)
    gemini = FakeLLM(response="from gemini", tokens=11)
    ollama = FakeLLM(response="from ollama", tokens=5)
    router = LLMRouter(ollama_client=ollama, gemini_client=gemini, quota_manager=qm)

    text1, tokens1, tier1 = await router.complete("p1", task="orchestrator")
    assert (text1, tokens1, tier1) == ("from gemini", 11, "gemini")
    assert (await qm.get_call_count("gemini")) == 1

    # Quota exhausted -> skips Gemini and falls back to Ollama.
    text2, tokens2, tier2 = await router.complete("p2", task="orchestrator")
    assert (text2, tokens2, tier2) == ("from ollama", 5, "ollama")
    assert len(gemini.calls) == 1
    assert len(ollama.calls) == 1
    assert await qm.get_call_count("gemini") == 1  # skipped call did not increment
    # First Gemini call recorded tokens without double-incrementing call_count.
    status = await qm.get_status()
    assert status["gemini"]["calls_used"] == 1
    assert status["gemini"]["tokens_used"] == 11
    assert status["ollama"]["calls_used"] == 1
    assert status["ollama"]["tokens_used"] == 5


async def test_router_gemini_error_and_unavailable_fall_back_to_ollama(
    db_engine_and_factory, monkeypatch
):
    _, factory = db_engine_and_factory
    monkeypatch.setitem(qm_module._TIER_QUOTAS, "gemini", 5)
    _fix_today(monkeypatch)
    qm = QuotaManager(factory)

    gemini_err = FakeLLM(error=RuntimeError("429 quota exhausted"))
    ollama = FakeLLM(response="local")
    router = LLMRouter(ollama_client=ollama, gemini_client=gemini_err, quota_manager=qm)
    result = await router.complete("p", task="orchestrator")
    assert result == ("local", 7, "ollama")
    # Failed attempt still consumes the scarce Gemini quota slot (documented behavior).
    assert await qm.get_call_count("gemini") == 1

    gemini_down = FakeLLM(available=False)
    ollama2 = FakeLLM(response="local2")
    router2 = LLMRouter(ollama_client=ollama2, gemini_client=gemini_down, quota_manager=qm)
    result2 = await router2.complete("p", task="orchestrator")
    assert result2 == ("local2", 7, "ollama")
    assert gemini_down.calls == []
    assert await qm.get_call_count("gemini") == 1

    # No Gemini client at all.
    ollama3 = FakeLLM(response="local3")
    router3 = LLMRouter(ollama_client=ollama3)
    assert await router3.complete("p", task="reversal_review") == ("local3", 7, "ollama")


async def test_router_gemini_lite_primary_fallback_and_unavailable(
    db_engine_and_factory, monkeypatch
):
    _, factory = db_engine_and_factory
    _fix_today(monkeypatch)
    qm = QuotaManager(factory)
    lite = FakeLLM(response="lite", tokens=13)
    ollama = FakeLLM(response="local", tokens=4)
    router = LLMRouter(
        ollama_client=ollama, gemini_lite_client=lite, quota_manager=qm
    )
    result = await router.complete("p", task="technical_analysis")
    assert result == ("lite", 13, "gemini_lite")
    assert lite.calls[0]["task_type"] == "technical_analysis"
    status = await qm.get_status()
    assert status["gemini_lite"]["calls_used"] == 1
    assert status["gemini_lite"]["tokens_used"] == 13

    # 429/RPM error falls back to Ollama.
    lite_err = FakeLLM(error=RuntimeError("HTTP 429 RPM"))
    ollama2 = FakeLLM(response="local2")
    router2 = LLMRouter(
        ollama_client=ollama2, gemini_lite_client=lite_err, quota_manager=qm
    )
    assert await router2.complete("p", task="fundamental_analysis") == ("local2", 7, "ollama")

    # Generic error also falls back to Ollama.
    lite_err2 = FakeLLM(error=RuntimeError("boom"))
    ollama3 = FakeLLM(response="local3")
    router3 = LLMRouter(
        ollama_client=ollama3, gemini_lite_client=lite_err2, quota_manager=qm
    )
    assert await router3.complete("p", task="macro_analysis") == ("local3", 7, "ollama")

    # Disabled/unavailable gemini_lite routes directly to Ollama.
    lite_down = FakeLLM(available=False)
    ollama4 = FakeLLM(response="local4")
    router4 = LLMRouter(
        ollama_client=ollama4, gemini_lite_client=lite_down, quota_manager=qm
    )
    assert await router4.complete("p", task="review") == ("local4", 7, "ollama")
    assert lite_down.calls == []


async def test_router_escalation_uses_azure_then_falls_back(db_engine_and_factory, monkeypatch):
    _, factory = db_engine_and_factory
    monkeypatch.setitem(qm_module._TIER_QUOTAS, "azure", 1)
    _fix_today(monkeypatch)
    qm = QuotaManager(factory)
    azure = FakeLLM(response="azure", tokens=20)
    ollama = FakeLLM(response="local", tokens=3)
    router = LLMRouter(
        ollama_client=ollama, azure_client=azure, quota_manager=qm
    )

    result = await router.complete("p", task="live_position_reeval", escalation_reason="risk")
    assert result == ("azure", 20, "azure")
    assert azure.calls[0]["escalation_reason"] == "risk"
    assert await qm.get_call_count("azure") == 1

    # Quota exhausted -> Ollama fallback (can_use path).
    result2 = await router.complete("p2", task="monthly_review")
    assert result2 == ("local", 3, "ollama")
    assert len(azure.calls) == 1

    # Azure error -> fallback; can_use does not consume quota so next call still tries.
    monkeypatch.setitem(qm_module._TIER_QUOTAS, "azure", 3)
    azure_err = FakeLLM(error=RuntimeError("azure down"))
    ollama2 = FakeLLM(response="local2")
    router2 = LLMRouter(ollama_client=ollama2, azure_client=azure_err, quota_manager=qm)
    assert await router2.complete("p", task="monthly_review") == ("local2", 7, "ollama")

    # Azure configured but no quota manager -> goes local without calling Azure.
    azure_unused = FakeLLM()
    ollama3 = FakeLLM(response="local3")
    router3 = LLMRouter(ollama_client=ollama3, azure_client=azure_unused)
    assert await router3.complete("p", task="monthly_review") == ("local3", 7, "ollama")
    assert azure_unused.calls == []


async def test_router_local_failure_raises_runtime_error():
    ollama = FakeLLM(error=RuntimeError("ollama down"))
    router = LLMRouter(ollama_client=ollama)
    with pytest.raises(RuntimeError, match="Local LLM failed"):
        await router.complete("p", task="technical_analysis")
