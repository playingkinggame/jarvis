"""Regression tests for the Groq "tool not in request.tools" failure.

Real log line that motivated these tests::

    attempted to call tool 'change_repo_visibility' which was not in request.tools

The per-message selector had dropped the tool because the message contained
typos ("visbiliet") or was a bare "yes".
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.agent import loop
from backend.agent.intent import hinted_tool_names, select_tool_names
from backend.agent.tool_registry import tool_schema_by_name
from backend.llm import LLMResult, MissingToolError, ProviderError, ToolCall
from backend.llm import router
from backend.llm.groq_client import missing_tool_name

GROQ_MESSAGE = (
    "Tool call validation failed: tool call validation failed: attempted to call "
    "tool 'change_repo_visibility' which was not in request.tools"
)


# --------------------------------------------------------------------------
# Typo-tolerant selection
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "change the visbiliet of the gitpilot repo to public",
        "can the visble of gitpilot repo to public",
        "make it privte",
        "make this repo public",
    ],
)
def test_visibility_requests_select_the_visibility_tool_even_with_typos(text):
    names = select_tool_names(None, text)
    assert "change_repo_visibility" in names
    assert len(names) <= 12


def test_delete_repo_request_selects_delete_tool_without_area_keywords():
    assert "delete_repo" in select_tool_names(None, "delete that repo for me")


def test_merge_and_branch_delete_hints():
    assert "merge_pull" in hinted_tool_names("please merge it")
    assert "delete_branch" in hinted_tool_names("remove the old branch")


def test_unrelated_text_gets_no_hint_and_still_has_search_and_memory_tools():
    assert hinted_tool_names("hello there, how are you") == []
    names = select_tool_names(None, "hello there, how are you")
    assert "search_github" in names and "recall" in names
    assert len(names) <= 12


def test_short_reply_keeps_previous_turn_tools():
    previous = ["change_repo_visibility", "get_repo", "search_github"]
    names = select_tool_names(None, "yes", previous_tools=previous)
    assert "change_repo_visibility" in names


# --------------------------------------------------------------------------
# Groq error parsing
# --------------------------------------------------------------------------
def test_missing_tool_name_is_parsed_from_groq_message():
    assert missing_tool_name(GROQ_MESSAGE) == "change_repo_visibility"
    assert missing_tool_name('attempted to call tool \\"a_b\\" which was not in request.tools') == "a_b"
    assert missing_tool_name("rate limited (HTTP 429)") is None


# --------------------------------------------------------------------------
# Self-healing retry in the router
# --------------------------------------------------------------------------
def _result(provider: str) -> LLMResult:
    return LLMResult(content="ok", provider=provider, model=f"{provider}-model")


def test_router_adds_missing_tool_and_retries_same_provider(monkeypatch):
    seen_tool_names: list[list[str]] = []

    async def groq(messages, tools, **kwargs):
        names = [tool["function"]["name"] for tool in tools]
        seen_tool_names.append(names)
        if "change_repo_visibility" not in names:
            raise MissingToolError("groq", "change_repo_visibility", GROQ_MESSAGE)
        return _result("groq")

    async def gemini(messages, tools, **kwargs):  # must not be needed
        raise AssertionError("fallback should not run")

    monkeypatch.setattr(
        router, "_attempts", lambda: [("groq", "m1", "k1", groq), ("gemini", "m2", "k2", gemini)]
    )
    router.reset_router_state()
    original = [{"type": "function", "function": {"name": "search_github"}}]
    result = asyncio.run(
        router.complete(
            [{"role": "user", "content": "yes"}],
            original,
            tool_lookup=tool_schema_by_name,
        )
    )
    assert result.provider == "groq" and result.fallback_used is False
    assert len(seen_tool_names) == 2
    assert "change_repo_visibility" in seen_tool_names[1]
    assert len(original) == 1, "the caller's tool list must not be mutated"


def test_router_falls_back_when_tool_is_unknown(monkeypatch):
    async def groq(messages, tools, **kwargs):
        raise MissingToolError("groq", "no_such_tool", GROQ_MESSAGE)

    async def gemini(messages, tools, **kwargs):
        return _result("gemini")

    monkeypatch.setattr(
        router, "_attempts", lambda: [("groq", "m1", "k1", groq), ("gemini", "m2", "k2", gemini)]
    )
    router.reset_router_state()
    result = asyncio.run(
        router.complete([{"role": "user", "content": "x"}], [], tool_lookup=tool_schema_by_name)
    )
    assert result.provider == "gemini" and result.fallback_used is True


def test_router_does_not_loop_forever_on_repeated_missing_tool(monkeypatch):
    calls = {"groq": 0}

    async def groq(messages, tools, **kwargs):
        calls["groq"] += 1
        raise MissingToolError("groq", "change_repo_visibility", GROQ_MESSAGE)

    async def gemini(messages, tools, **kwargs):
        return _result("gemini")

    monkeypatch.setattr(
        router, "_attempts", lambda: [("groq", "m1", "k1", groq), ("gemini", "m2", "k2", gemini)]
    )
    router.reset_router_state()
    result = asyncio.run(
        router.complete([{"role": "user", "content": "x"}], [], tool_lookup=tool_schema_by_name)
    )
    assert calls["groq"] == 2  # first call + exactly one healed retry
    assert result.provider == "gemini"


# --------------------------------------------------------------------------
# Second Gemini model
# --------------------------------------------------------------------------
def _fake_settings(**values):
    base = dict(
        groq_api_key="g",
        groq_model="groq-model",
        gemini_api_key="k",
        gemini_model="gemini-3.8-flash",
        gemini_fallback_model="gemini-3.5-flash-lite",
        max_agent_tool_calls=12,
    )
    base.update(values)
    return SimpleNamespace(**base)


def test_attempt_order_is_groq_then_gemini_then_gemini_backup(monkeypatch):
    monkeypatch.setattr(router, "get_settings", lambda: _fake_settings())
    attempts = router._attempts()
    assert [(name, model) for name, model, _k, _c in attempts] == [
        ("groq", "groq-model"),
        ("gemini", "gemini-3.8-flash"),
        ("gemini", "gemini-3.5-flash-lite"),
    ]


@pytest.mark.parametrize("backup", ["", "gemini-3.8-flash"])
def test_backup_gemini_model_can_be_disabled_or_is_not_duplicated(monkeypatch, backup):
    monkeypatch.setattr(router, "get_settings", lambda: _fake_settings(gemini_fallback_model=backup))
    models = [model for _n, model, _k, _c in router._attempts()]
    assert models == ["groq-model", "gemini-3.8-flash"]


def test_backup_gemini_model_answers_when_primary_gemini_is_overloaded(monkeypatch):
    async def groq(messages, tools, **kwargs):
        raise ProviderError("groq", "rate limited", status_code=429, retryable=True)

    async def gemini(messages, tools, *, model, **kwargs):
        if model == "gemini-3.8-flash":
            raise ProviderError("gemini", "Gemini is temporarily unavailable", status_code=503, retryable=True)
        return LLMResult(content="ok", provider="gemini", model=model)

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [
            ("groq", "groq-model", "k", groq),
            ("gemini", "gemini-3.8-flash", "k", gemini),
            ("gemini", "gemini-3.5-flash-lite", "k", gemini),
        ],
    )
    monkeypatch.setattr(router.asyncio, "sleep", lambda *_a, **_k: _noop())
    router.reset_router_state()
    result = asyncio.run(router.complete([{"role": "user", "content": "hi"}]))
    assert result.model == "gemini-3.5-flash-lite"
    assert result.fallback_used is True


async def _noop():
    return None


# --------------------------------------------------------------------------
# loop.py regressions
# --------------------------------------------------------------------------
def test_project_context_builds_for_an_attached_folder(tmp_path):
    """``loop`` used asyncio without importing it, so this silently returned ''."""
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    block = asyncio.run(loop._project_context(str(tmp_path)))
    assert "attached this local project" in block


def test_typed_yes_cannot_run_a_destructive_tool():
    call = ToolCall(id="1", name="change_repo_visibility", arguments={"repo": "a/b", "private": False})
    context = loop.ToolContext(session_id="s", dry_run=False, confirmed=False)
    outcome = asyncio.run(loop._execute_call(call, context))
    assert outcome.success is False
    assert "Approve button" in outcome.result.summary
