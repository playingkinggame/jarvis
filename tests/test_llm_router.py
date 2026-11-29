"""LLM router tests with fake provider callables (no HTTP, no keys)."""

from __future__ import annotations

import asyncio

import pytest

from backend.llm import LLMError, LLMNotConfigured, LLMResult, ProviderError
from backend.llm import router


def fake_result(provider: str, content: str = "ok") -> LLMResult:
    return LLMResult(content=content, provider=provider, model=f"{provider}-model")


def test_no_provider_raises_not_configured(monkeypatch):
    monkeypatch.setattr(router, "_attempts", lambda: [])
    with pytest.raises(LLMNotConfigured):
        asyncio.run(router.complete([{"role": "user", "content": "hi"}]))


def test_primary_provider_answers(monkeypatch):
    async def primary(messages, tools, **kwargs):
        return fake_result("groq")

    monkeypatch.setattr(router, "_attempts", lambda: [("groq", "m", "k", primary)])
    router.reset_router_state()
    result = asyncio.run(router.complete([{"role": "user", "content": "hi"}]))
    assert result.provider == "groq"
    assert result.fallback_used is False
    assert router.current_provider() == "groq"


def test_fallback_provider_answers_after_failure(monkeypatch):
    async def primary(messages, tools, **kwargs):
        raise ProviderError("groq", "rate limited", status_code=429, retryable=True)

    async def fallback(messages, tools, **kwargs):
        return fake_result("gemini")

    monkeypatch.setattr(
        router, "_attempts", lambda: [("groq", "m1", "k1", primary), ("gemini", "m2", "k2", fallback)]
    )
    router.reset_router_state()
    result = asyncio.run(router.complete([{"role": "user", "content": "hi"}]))
    assert result.provider == "gemini"
    assert result.fallback_used is True
    assert router.router_state().fallback_calls == 1


def test_all_providers_failing_raises(monkeypatch):
    async def failing(messages, tools, **kwargs):
        raise ProviderError("groq", "boom", retryable=True)

    monkeypatch.setattr(router, "_attempts", lambda: [("groq", "m", "k", failing)])
    router.reset_router_state()
    with pytest.raises(LLMError):
        asyncio.run(router.complete([{"role": "user", "content": "hi"}]))
    assert router.router_state().last_error
