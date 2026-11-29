"""Regression tests for the router's turn stickiness and fallback invariants.

The real-world failure was:

    call 1  groq OK
    call 2  groq OK            (the turn becomes "sticky groq")
    call 3  groq SKIPPED token budget
            gemini SKIPPED sticky groq
            -> 502 "The AI providers are busy right now"

A skip is not a failure: at least one configured provider must always be tried.
"""

from __future__ import annotations

import logging
import random

import pytest

from backend.llm import LLMError, LLMResult, ProviderError
from backend.llm import router


def _result(provider: str, model: str | None = None, content: str = "ok") -> LLMResult:
    return LLMResult(content=content, provider=provider, model=model or f"{provider}-model")


def _settings(monkeypatch, *, limit: int = 8000, groq: bool = True, gemini: bool = True):
    settings = router.get_settings()
    monkeypatch.setattr(settings, "groq_api_key", "groq-key" if groq else "", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "gemini-key" if gemini else "", raising=False)
    monkeypatch.setattr(settings, "groq_model", "groq-model", raising=False)
    monkeypatch.setattr(settings, "gemini_model", "gemini-model", raising=False)
    monkeypatch.setattr(settings, "gemini_fallback_model", "gemini-backup", raising=False)
    monkeypatch.setattr(settings, "groq_tpm_limit", limit, raising=False)
    return settings


@pytest.mark.asyncio
async def test_budget_skip_after_groq_answered_still_uses_gemini(monkeypatch):
    """REPRODUCTION: sticky groq must never make call 3 fail with zero attempts."""
    _settings(monkeypatch)
    calls: list[str] = []

    async def groq(messages, tools, **kwargs):
        calls.append("groq")
        return LLMResult(
            content="groq answer",
            provider="groq",
            model="groq-model",
            usage={"total_tokens": 3000},
        )

    async def gemini(messages, tools, **kwargs):
        calls.append("gemini")
        return _result("gemini", "gemini-model", "gemini answer")

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [("groq", "groq-model", "k", groq), ("gemini", "gemini-model", "k", gemini)],
    )
    router.reset_router_state()

    first = await router.complete([{"role": "user", "content": "one"}], turn="turn-1")
    second = await router.complete([{"role": "user", "content": "two"}], turn="turn-1")
    assert first.provider == second.provider == "groq"
    assert calls == ["groq", "groq"]

    # ~6000 tokens are already used; this request would cross the 85% cap.
    third = await router.complete(
        [{"role": "user", "content": "x" * 4000}],
        [{"type": "function", "function": {"name": "demo", "description": "x" * 400}}],
        turn="turn-1",
    )

    assert third.provider == "gemini"
    assert calls == ["groq", "groq", "gemini"], "the turn must continue on Gemini"


@pytest.mark.asyncio
async def test_budget_skip_logs_used_request_limit_and_the_fallback(monkeypatch, caplog):
    _settings(monkeypatch)
    calls: list[str] = []

    async def groq(messages, tools, **kwargs):
        calls.append("groq")
        return _result("groq", "groq-model")

    async def gemini(messages, tools, **kwargs):
        calls.append("gemini")
        return _result("gemini", "gemini-model")

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [("groq", "groq-model", "k", groq), ("gemini", "gemini-model", "k", gemini)],
    )
    router.reset_router_state()
    router._record_tokens(7000)

    with caplog.at_level(logging.WARNING, logger="backend.llm.router"):
        result = await router.complete([{"role": "user", "content": "x" * 4000}], turn="turn-log")

    assert result.provider == "gemini"
    assert calls == ["gemini"]
    assert "used 7000 + request" in caplog.text
    assert "of limit 8000" in caplog.text
    assert "-> using gemini/gemini-model" in caplog.text


@pytest.mark.asyncio
async def test_sticky_only_keeps_a_turn_on_gemini_after_a_real_switch(monkeypatch):
    """Groq answering does not pin the turn to Groq; Gemini answering does pin it."""
    _settings(monkeypatch)
    calls: list[str] = []

    async def groq(messages, tools, **kwargs):
        calls.append("groq")
        return _result("groq", "groq-model")

    async def gemini(messages, tools, **kwargs):
        calls.append("gemini")
        return _result("gemini", "gemini-model")

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [("groq", "groq-model", "k", groq), ("gemini", "gemini-model", "k", gemini)],
    )
    router.reset_router_state()

    # A turn that never switched to Gemini is not sticky at all.
    await router.complete([{"role": "user", "content": "hi"}], turn="turn-a")
    assert router._skip_reason("gemini", "gemini-model", 10, "turn-a") == ""
    assert router._skip_reason("groq", "groq-model", 10, "turn-a") == ""

    # After a real switch, the rest of that turn stays on Gemini.
    router._remember_sticky("gemini", "gemini-model", "turn-b")
    assert "sticky" in router._skip_reason("groq", "groq-model", 10, "turn-b")
    assert router._skip_reason("gemini", "gemini-model", 10, "turn-b") == ""
    assert router._skip_reason("gemini", "gemini-model", 10, "another-turn") == ""


@pytest.mark.asyncio
async def test_gemini_failure_in_a_sticky_turn_falls_through_to_sibling_then_groq(monkeypatch):
    _settings(monkeypatch)
    calls: list[str] = []

    async def groq(messages, tools, **kwargs):
        calls.append("groq")
        return _result("groq", "groq-model")

    async def gemini(messages, tools, *, model, **kwargs):
        calls.append(model)
        if model == "gemini-model":
            raise ProviderError("gemini", "overloaded", status_code=503, retryable=True)
        raise ProviderError("gemini", "still overloaded", status_code=503, retryable=True)

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [
            ("groq", "groq-model", "k", groq),
            ("gemini", "gemini-model", "k", gemini),
            ("gemini", "gemini-backup", "k", gemini),
        ],
    )
    router.reset_router_state()
    router._remember_sticky("gemini", "gemini-model", "turn-c")

    result = await router.complete([{"role": "user", "content": "hi"}], turn="turn-c")

    assert result.provider == "groq"
    assert calls == ["gemini-model", "gemini-backup", "groq"]


@pytest.mark.asyncio
async def test_cooldown_plus_gemini_429_force_tries_before_giving_up(monkeypatch):
    _settings(monkeypatch)
    calls: list[str] = []

    async def groq(messages, tools, **kwargs):
        calls.append("groq")
        raise ProviderError("groq", "still limited", status_code=429, retryable=True)

    async def gemini(messages, tools, **kwargs):
        calls.append("gemini")
        raise ProviderError("gemini", "rate limited", status_code=429, retryable=True)

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [("groq", "groq-model", "k", groq), ("gemini", "gemini-model", "k", gemini)],
    )
    router.reset_router_state()
    router._groq_cooldown_until = router.time.time() + 30

    with pytest.raises(LLMError):
        await router.complete([{"role": "user", "content": "hi"}])

    assert calls == ["gemini", "groq"], "a skipped provider is force-tried before the error"


@pytest.mark.asyncio
async def test_router_never_reports_all_failed_with_zero_attempts(monkeypatch):
    """Property-style: random skips and failures still attempt at least one provider."""
    _settings(monkeypatch)
    rng = random.Random(7)

    for _ in range(40):
        providers = [("groq", "groq-model", "k"), ("gemini", "gemini-model", "k"),
                     ("gemini", "gemini-backup", "k")]
        attempted: list[str] = []

        async def call(messages, tools, *, model, **kwargs):
            attempted.append(model)
            raise ProviderError(model, "boom", status_code=500, retryable=True)

        def attempts():
            return [(name, model, key, call) for name, model, key in providers]

        reasons = {model: rng.choice(["", "cooldown 5s", "token budget 9000/8000", "sticky gemini"])
                   for _name, model, _key in providers}

        monkeypatch.setattr(router, "_attempts", attempts)
        monkeypatch.setattr(
            router,
            "_skip_reason",
            lambda provider, model, estimate, turn: reasons[model],
        )
        router.reset_router_state()

        with pytest.raises(LLMError):
            await router.complete([{"role": "user", "content": "hi"}])
        assert attempted, f"zero attempts for skip reasons {reasons}"
