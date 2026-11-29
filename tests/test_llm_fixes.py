"""Regression tests for Gemini schemas, Groq 429 retry and tool selection."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from backend.agent import loop
from backend.agent.intent import ALWAYS_TOOL_NAMES, select_tool_names
from backend.agent.tool_registry import ToolContext, all_tools, tool_schemas
from backend.config import get_settings
from backend.llm import LLMResult, ProviderError, ToolCall
from backend.llm import gemini_client, groq_client, router
from backend.llm.tool_schemas import build_gemini_declaration


def _walk_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _walk_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_keys(item)


def test_tool_selection_stays_small_and_always_includes_search_and_memory():
    for intent in ("projects", "publish", "memory", "profile", "repos", "branches", "files", "general"):
        names = select_tool_names(intent)
        assert 8 <= len(names) <= 12, intent
        assert len(names) == len(set(names)), intent
        assert set(ALWAYS_TOOL_NAMES).issubset(names), intent

    publish_names = set(select_tool_names("publish"))
    assert {"preview_publish", "publish_project", "push_changes"}.issubset(publish_names)
    assert "delete_repo" not in publish_names

    schemas = tool_schemas(intent="publish")
    assert len(schemas) <= 12
    assert all(schema["type"] == "function" for schema in schemas)


def test_tool_descriptions_are_one_short_line():
    for spec in all_tools():
        assert "\n" not in spec.description
        assert len(spec.description) <= 180


def test_gemini_schema_drops_unsupported_keywords_and_resolves_nullable_refs():
    spec = {
        "name": "demo_tool",
        "description": "Demo.",
        "parameters": {
            "type": "object",
            "title": "Root",
            "additionalProperties": False,
            "$defs": {
                "Repo": {
                    "type": "object",
                    "title": "Repo",
                    "additionalProperties": False,
                    "properties": {"name": {"type": "string", "default": "x"}},
                }
            },
            "properties": {
                "repo": {"anyOf": [{"$ref": "#/$defs/Repo"}, {"type": "null"}]},
                "note": {"type": ["string", "null"], "default": "", "title": "Note"},
                "labels": {
                    "type": "array",
                    "items": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Label"},
                },
                "meta": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "properties": {"count": {"type": "integer", "default": 0}},
                },
            },
            "required": ["repo", "missing"],
        },
    }

    params = build_gemini_declaration(spec)["parameters"]
    keys = set(_walk_keys(params))
    for banned in ("$defs", "$ref", "additionalProperties", "default", "title", "anyOf"):
        assert banned not in keys

    assert params["type"] == "object"
    assert params["required"] == ["repo"]
    assert params["properties"]["repo"]["type"] == "object"
    assert params["properties"]["repo"]["properties"]["name"]["type"] == "string"
    assert params["properties"]["note"]["type"] == "string"
    assert params["properties"]["labels"]["items"]["type"] == "string"
    assert params["properties"]["meta"]["properties"]["count"]["type"] == "integer"


def test_gemini_payload_omits_sampling_and_converts_tool_roles():
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": ""},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "get_repo", "arguments": "{\"repo\": \"acme/demo\"}"},
                 "provider_meta": {"gemini": {"thoughtSignature": "dummy_sig"}}}
            ],
        },
        {"role": "tool", "name": "get_repo", "content": "{\"ok\": true}"},
        {"role": "assistant", "content": "Done."},
    ]

    payload = gemini_client.build_payload(messages, tools=[])
    assert "generationConfig" not in payload
    assert payload["systemInstruction"]["parts"][0]["text"] == "Be brief."

    contents = payload["contents"]
    assert [item["role"] for item in contents] == ["user", "model", "user", "model"]
    assert contents[0]["parts"] == [{"text": "first"}, {"text": "second"}]
    assert contents[1]["parts"][0]["functionCall"]["name"] == "get_repo"
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "get_repo"
    assert contents[3]["parts"] == [{"text": "Done."}]

    thinking = gemini_client.build_payload(
        [{"role": "user", "content": "hi"}], [], thinking_level="low"
    )
    assert thinking["generationConfig"] == {"thinkingConfig": {"thinkingLevel": "low"}}
    with pytest.raises(ValueError):
        gemini_client.build_payload(
            [{"role": "user", "content": "hi"}], [], thinking_level="minimal"
        )


def test_gemini_400_uses_real_reason_not_model_hint(monkeypatch, caplog):
    body = {
        "error": {
            "code": 400,
            "message": "Invalid JSON payload received. Unknown name 'temperature' at 'generation_config'.",
            "status": "INVALID_ARGUMENT",
        }
    }

    class FakeResponse:
        status_code = 400
        text = str(body)

        def json(self):
            return body

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            assert "temperature" not in (json or {}).get("generationConfig", {})
            return FakeResponse()

    monkeypatch.setattr(gemini_client.httpx, "AsyncClient", FakeClient)
    with pytest.raises(ProviderError) as info:
        asyncio.run(
            gemini_client.chat(
                [{"role": "user", "content": "hi"}],
                model="gemini-3.8-flash",
                api_key="AIza" + "x" * 30,
            )
        )

    message = str(info.value)
    assert "Invalid JSON payload received" in message
    assert "check GEMINI_MODEL" not in message
    assert "AIza" not in message
    assert "Gemini HTTP 400 response body" in caplog.text


def test_groq_429_header_is_parsed_as_seconds():
    from types import SimpleNamespace

    from backend.llm.groq_client import _retry_after

    exc = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "3"}))
    assert _retry_after(exc) == 3.0


def test_groq_429_waits_and_retries_once(monkeypatch):
    calls: list[int] = []
    sleeps: list[float] = []

    async def primary(messages, tools, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ProviderError(
                "groq",
                "rate limited (HTTP 429)",
                status_code=429,
                retryable=True,
                retry_after=1.5,
            )
        return LLMResult(content="retried", provider="groq", model="m")

    async def fallback(messages, tools, **kwargs):
        raise AssertionError("Gemini should not be called after a successful retry")

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [("groq", "m", "k", primary), ("gemini", "g", "k", fallback)],
    )
    monkeypatch.setattr(router.asyncio, "sleep", fake_sleep)
    router.reset_router_state()

    result = asyncio.run(router.complete([{"role": "user", "content": "hi"}]))

    assert result.provider == "groq"
    assert len(calls) == 2
    assert sleeps == [1.5]


def test_groq_429_long_hint_skips_the_wait_and_falls_back(monkeypatch):
    """A retry hint above the ceiling is not slept on: Gemini answers now."""
    calls: list[int] = []
    sleeps: list[float] = []

    async def primary(messages, tools, **kwargs):
        calls.append(1)
        raise ProviderError(
            "groq",
            "rate limited (HTTP 429)",
            status_code=429,
            retryable=True,
            retry_after=9.0,
        )

    async def fallback(messages, tools, **kwargs):
        return LLMResult(content="from gemini", provider="gemini", model="g")

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(
        router,
        "_attempts",
        lambda: [("groq", "m", "k", primary), ("gemini", "g", "k", fallback)],
    )
    monkeypatch.setattr(router.asyncio, "sleep", fake_sleep)
    router.reset_router_state()

    result = asyncio.run(router.complete([{"role": "user", "content": "hi"}]))

    assert result.provider == "gemini"
    assert len(calls) == 1, "Groq must not be retried when the window is long"
    assert sleeps == [], "the turn must not block on a long rate-limit window"
    assert router.retry_hint() is not None, "Groq should be cooling down"
    # Cooldown and the turn's stickiness both keep Groq out of the next request.
    assert router._skip_reason("groq", "m", 100, None) != ""


def test_short_yes_keeps_previous_visibility_tool():
    previous = [
        "search_github",
        "recall",
        "search_actions",
        "remember",
        "list_memories",
        "change_repo_visibility",
        "list_repos",
    ]
    names = select_tool_names("general", "yes", previous_tools=previous)
    assert "change_repo_visibility" in names
    assert names[: len(previous)] == previous


def test_short_yes_keeps_recent_tool_even_with_different_area():
    names = select_tool_names(
        "profile",
        "yes",
        recent_tools=["change_repo_visibility"],
        previous_tools=["get_profile"],
    )
    assert "change_repo_visibility" in names
    assert "get_profile" in names


def test_history_trim_never_splits_tool_call_group():
    messages = [
        {"role": "user", "content": "delete it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "delete_repo", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "delete_repo", "content": "done"},
        {"role": "user", "content": "thanks"},
    ]
    trimmed = loop.trim_history(messages, max_messages=2, max_chars=10_000)
    assert trimmed == [{"role": "user", "content": "thanks"}]
    assert all(item.get("role") != "tool" for item in trimmed)


def test_history_trim_keeps_complete_tool_group_together():
    messages = [
        {"role": "user", "content": "delete it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "delete_repo", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "delete_repo", "content": "done"},
        {"role": "user", "content": "thanks"},
    ]
    trimmed = loop.trim_history(messages, max_messages=3, max_chars=10_000)
    assert [item.get("role") for item in trimmed] == ["assistant", "tool", "user"]


def test_groq_400_reason_is_surfaced():
    class FakeResponse:
        text = '{"error":{"message":"tool history references unavailable tool"}}'

        def json(self):
            return {"error": {"message": "tool history references unavailable tool"}}

    from types import SimpleNamespace

    exc = SimpleNamespace(response=FakeResponse())
    reason = groq_client._error_reason(exc)
    assert "unavailable tool" in reason
    assert "check GROQ" not in groq_client._status_message(400, reason)


def test_gemini_503_fails_fast_without_sleeping(monkeypatch):
    sleeps: list[float] = []
    calls: list[int] = []

    class FakeResponse:
        status_code = 503
        text = '{"error":{"message":"backend unavailable"}}'
        headers: dict[str, str] = {}

        def json(self):
            return {"error": {"message": "backend unavailable"}}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            calls.append(1)
            return FakeResponse()

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(gemini_client.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(gemini_client.asyncio, "sleep", fake_sleep)
    with pytest.raises(ProviderError) as info:
        asyncio.run(
            gemini_client.chat(
                [{"role": "user", "content": "hi"}],
                model="gemini-3.8-flash",
                api_key="AIza" + "x" * 30,
            )
        )

    # An overloaded model is never slept on: one call, no delay, and the error
    # carries the status so the router can bench the model and use the backup.
    assert len(calls) == 1
    assert sleeps == []
    assert str(info.value) == "Gemini is temporarily unavailable"
    assert info.value.status_code == 503
    assert info.value.retryable is True


def test_gemini_500_gets_one_quick_retry(monkeypatch):
    sleeps: list[float] = []
    calls: list[int] = []

    class FakeResponse:
        def __init__(self, status):
            self.status_code = status
            self.text = "{}"
            self.headers: dict[str, str] = {}

        def json(self):
            if self.status_code == 200:
                return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
            return {"error": {"message": "blip"}}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            calls.append(1)
            return FakeResponse(500 if len(calls) == 1 else 200)

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(gemini_client.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(gemini_client.asyncio, "sleep", fake_sleep)
    result = asyncio.run(
        gemini_client.chat(
            [{"role": "user", "content": "hi"}],
            model="gemini-3.8-flash",
            api_key="AIza" + "x" * 30,
        )
    )
    assert result.content == "ok"
    assert len(calls) == 2
    assert sleeps == [0.4]


def test_gemini_thinking_level_rejected_is_retried_without_it(monkeypatch):
    bodies: list[dict] = []

    class FakeResponse:
        def __init__(self, status, text):
            self.status_code = status
            self.text = text
            self.headers: dict[str, str] = {}

        def json(self):
            if self.status_code == 200:
                return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
            return {"error": {"message": "thinking level not supported"}}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            bodies.append(json)
            if "thinkingConfig" in (json or {}).get("generationConfig", {}):
                return FakeResponse(400, "thinking level not supported")
            return FakeResponse(200, "{}")

    monkeypatch.setattr(gemini_client.httpx, "AsyncClient", FakeClient)
    result = asyncio.run(
        gemini_client.chat(
            [{"role": "user", "content": "hi"}],
            model="gemini-3.5-flash-lite",
            api_key="AIza" + "x" * 30,
            thinking_level="low",
        )
    )
    assert result.content == "ok"
    assert len(bodies) == 2
    assert "generationConfig" not in bodies[1]


def test_destructive_tool_requires_confirmation_button(monkeypatch):
    async def fake_complete(messages, tools, **kwargs):
        return LLMResult(
            content="",
            provider="fake",
            model="fake",
            tool_calls=[
                ToolCall(
                    id="call-visibility",
                    name="change_repo_visibility",
                    arguments={"repo": "acme/demo", "private": True},
                )
            ],
        )

    async def forbidden_execute(*args, **kwargs):
        raise AssertionError("destructive action executed without the button")

    monkeypatch.setattr(loop, "complete", fake_complete)
    monkeypatch.setattr(loop, "execute_tool", forbidden_execute)
    result = asyncio.run(
        loop.run_agent(
            [{"role": "user", "content": "make acme/demo private"}],
            session_id="destructive-button-test",
        )
    )
    assert result.pending is not None
    assert result.pending.tool_name == "change_repo_visibility"

    # A typed follow-up is still only a new pending action, never execution.
    typed = asyncio.run(
        loop.run_agent(
            [{"role": "user", "content": "yes"}],
            session_id="destructive-button-test",
        )
    )
    assert typed.pending is not None
    assert typed.pending.tool_name == "change_repo_visibility"


def test_delete_repo_requires_exact_typed_name(monkeypatch):
    async def fake_complete(messages, tools, **kwargs):
        return LLMResult(
            content="",
            provider="fake",
            model="fake",
            tool_calls=[
                ToolCall(
                    id="call-delete",
                    name="delete_repo",
                    arguments={"repo": "acme/delete-me"},
                )
            ],
        )

    monkeypatch.setattr(loop, "complete", fake_complete)
    session = "delete-repo-typing-test"
    result = asyncio.run(
        loop.run_agent(
            [{"role": "user", "content": "delete acme/delete-me"}],
            session_id=session,
        )
    )
    assert result.pending is not None

    from backend.agent.confirmations import ConfirmationMismatch, get_pending

    with pytest.raises(ConfirmationMismatch):
        asyncio.run(
            loop.resolve_confirmation(
                session,
                result.pending.id,
                approve=True,
                repo_name="wrong-name",
            )
        )
    # A wrong name must not consume the pending token.
    assert get_pending(result.pending.id) is not None


def test_unconfirmed_destructive_tool_is_refused():
    outcome = asyncio.run(
        loop._execute_call(
            ToolCall(
                id="direct-destructive",
                name="change_repo_visibility",
                arguments={"repo": "acme/demo", "private": True},
            ),
            ToolContext(),
        )
    )
    assert outcome.success is False
    assert "Approve button" in outcome.result.summary


def test_api_status_errors_include_real_reason(monkeypatch):
    assert groq_client._status_message(400, "history has an unknown tool") == (
        "request rejected (HTTP 400): history has an unknown tool"
    )


def test_gemini_model_not_found_lists_available_models(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "gemini_api_key", "test-key", raising=False)
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.8-flash", raising=False)

    async def failing_chat(*args, **kwargs):
        raise ProviderError("gemini", "model not found (HTTP 404)", status_code=404)

    async def fake_models(**kwargs):
        return ["gemini-3.8-flash", "gemini-3.8-pro"]

    monkeypatch.setattr(gemini_client, "chat", failing_chat)
    monkeypatch.setattr(gemini_client, "list_models", fake_models)

    from backend.routes.settings import test_gemini

    with pytest.raises(HTTPException) as info:
        asyncio.run(test_gemini())

    assert info.value.status_code == 400
    assert info.value.detail["available_models"] == ["gemini-3.8-flash", "gemini-3.8-pro"]
