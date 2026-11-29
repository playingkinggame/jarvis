"""Speed regressions: an overloaded Gemini model must cost one failure, not a minute.

Replays the reported log: Groq over its token budget, ``gemini-3.8-flash`` answering
503, ``gemini-3.5-flash-lite`` healthy.
"""

from __future__ import annotations

import time

import pytest

from backend.llm import LLMResult, ProviderError
from backend.llm import router


def _settings(monkeypatch):
    settings = router.get_settings()
    monkeypatch.setattr(settings, "groq_api_key", "k", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "k", raising=False)
    monkeypatch.setattr(settings, "groq_model", "groq-model", raising=False)
    monkeypatch.setattr(settings, "gemini_model", "gemini-main", raising=False)
    monkeypatch.setattr(settings, "gemini_fallback_model", "gemini-lite", raising=False)
    monkeypatch.setattr(settings, "groq_tpm_limit", 8000, raising=False)
    monkeypatch.setattr(settings, "model_cooldown_seconds", 45, raising=False)


def _install(monkeypatch, calls):
    async def groq(messages, tools, **kwargs):
        calls.append("groq")
        return LLMResult(content="g", provider="groq", model="groq-model", usage={"total_tokens": 100})

    async def main(messages, tools, **kwargs):
        calls.append("main")
        raise ProviderError("gemini", "Gemini is temporarily unavailable", status_code=503, retryable=True)

    async def lite(messages, tools, **kwargs):
        calls.append("lite")
        return LLMResult(content="l", provider="gemini", model="gemini-lite")

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [
            ("groq", "groq-model", "k", groq),
            ("gemini", "gemini-main", "k", main),
            ("gemini", "gemini-lite", "k", lite),
        ],
    )
    router.reset_router_state()


@pytest.mark.asyncio
async def test_failed_gemini_model_is_benched_and_skipped_next_turn(monkeypatch):
    _settings(monkeypatch)
    calls: list[str] = []
    _install(monkeypatch, calls)
    router._record_tokens(7900)  # Groq budget is exhausted

    first = await router.complete([{"role": "user", "content": "a"}], turn="t1")
    assert first.model == "gemini-lite"
    assert calls == ["main", "lite"]  # paid the 503 once

    calls.clear()
    second = await router.complete([{"role": "user", "content": "b"}], turn="t2")
    assert second.model == "gemini-lite"
    assert calls == ["lite"], "the benched model must not be called again"


@pytest.mark.asyncio
async def test_benched_model_is_tried_again_after_cooldown(monkeypatch):
    _settings(monkeypatch)
    calls: list[str] = []
    _install(monkeypatch, calls)
    router._record_tokens(7900)
    await router.complete([{"role": "user", "content": "a"}], turn="t1")

    router._model_down_until[("gemini", "gemini-main")] = time.time() - 1  # expired
    calls.clear()
    await router.complete([{"role": "user", "content": "b"}], turn="t2")
    assert calls[0] == "main"


@pytest.mark.asyncio
async def test_if_every_model_is_benched_one_is_still_tried(monkeypatch):
    _settings(monkeypatch)
    calls: list[str] = []
    _install(monkeypatch, calls)
    router._record_tokens(7900)
    router._bench_model("gemini", "gemini-main")
    router._bench_model("gemini", "gemini-lite")

    result = await router.complete([{"role": "user", "content": "x"}], turn="t3")
    assert result.content in {"l", "g"}


def test_budget_wait_is_short_when_old_usage_is_about_to_expire(monkeypatch):
    _settings(monkeypatch)
    router.reset_router_state()
    router._token_events.append((time.time() - 58, 7000))
    wait = router._budget_wait(2000)
    assert 0 < wait <= 3.0
