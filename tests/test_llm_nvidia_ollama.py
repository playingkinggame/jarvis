"""Groq -> NVIDIA -> Gemini -> local Ollama: ordering, fallback, stickiness and the two new clients."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from backend.llm import LLMError, LLMResult, ProviderError
from backend.llm import nvidia_client, ollama_client, router

TOOL = {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {}}}}


def _settings(monkeypatch, *, groq=True, nvidia=True, gemini=True, ollama=True, primary="groq"):
    s = router.get_settings()
    for name, value in {
        "groq_api_key": "groq-key" if groq else "", "groq_model": "groq-model",
        "nvidia_api_key": "nvidia-key" if nvidia else "", "nvidia_model": "nvidia-model",
        "gemini_api_key": "gemini-key" if gemini else "", "gemini_model": "gemini-model",
        "gemini_fallback_model": "gemini-backup",
        "ollama_model": "qwen3:4b" if ollama else "", "llm_primary": primary,
    }.items():
        monkeypatch.setattr(s, name, value, raising=False)
    return s


def _ok(provider, text="ok"):
    return LLMResult(content=text, provider=provider, model=f"{provider}-model", usage={"total_tokens": 100})


class Recorder:
    """A fake provider that records its calls and either answers or raises."""

    def __init__(self, provider, fail=None):
        self.provider, self.fail, self.calls = provider, fail, 0

    async def __call__(self, messages, tools, **kwargs):
        self.calls += 1
        if self.fail:
            raise self.fail
        return _ok(self.provider)


def _wire(monkeypatch, **fakes):
    order = ["groq", "nvidia", "gemini", "ollama"]
    monkeypatch.setattr(router, "_attempts", lambda: [(n, f"{n}-model", "k", fakes[n]) for n in order if n in fakes])
    router.reset_router_state()


# ------------------------------------------------------------------ configuration and order
def test_attempt_order_is_groq_nvidia_gemini_then_ollama(monkeypatch):
    _settings(monkeypatch)
    assert [a[0] for a in router._attempts()] == ["groq", "nvidia", "gemini", "gemini", "ollama"]


def test_a_provider_without_a_key_or_model_is_left_out(monkeypatch):
    _settings(monkeypatch, nvidia=False, ollama=False)
    assert [a[0] for a in router._attempts()] == ["groq", "gemini", "gemini"]


def test_gemini_primary_still_keeps_ollama_last(monkeypatch):
    _settings(monkeypatch, primary="gemini")
    names = [a[0] for a in router._attempts()]
    assert names[0] == "gemini" and names[-1] == "ollama"


def test_ollama_alone_counts_as_a_configured_llm(monkeypatch):
    s = _settings(monkeypatch, groq=False, nvidia=False, gemini=False)
    assert s.llm_configured and s.provider_ready("ollama") and not s.provider_ready("nvidia")
    monkeypatch.setattr(s, "ollama_model", "", raising=False)
    assert not s.llm_configured


# ------------------------------------------------------------------ routing between providers
@pytest.mark.asyncio
async def test_nvidia_takes_over_when_groq_is_rate_limited(monkeypatch):
    groq = Recorder("groq", ProviderError("groq", "rate limited", status_code=429, retryable=True, retry_after=30))
    nvidia, gemini = Recorder("nvidia"), Recorder("gemini")
    _wire(monkeypatch, groq=groq, nvidia=nvidia, gemini=gemini)
    result = await router.complete([{"role": "user", "content": "hi"}], turn="t1")
    assert result.provider == "nvidia" and result.fallback_used and gemini.calls == 0


@pytest.mark.asyncio
async def test_a_turn_that_moved_to_nvidia_does_not_go_back_to_groq(monkeypatch):
    groq = Recorder("groq", ProviderError("groq", "rate limited", status_code=429, retryable=True, retry_after=30))
    nvidia = Recorder("nvidia")
    _wire(monkeypatch, groq=groq, nvidia=nvidia, gemini=Recorder("gemini"))
    await router.complete([{"role": "user", "content": "one"}], turn="t2")
    await router.complete([{"role": "user", "content": "two"}], turn="t2")
    assert nvidia.calls == 2 and groq.calls == 1               # step two went straight to NVIDIA


@pytest.mark.asyncio
async def test_a_failing_nvidia_is_benched_and_gemini_answers(monkeypatch):
    groq = Recorder("groq", ProviderError("groq", "rate limited", status_code=429, retryable=True, retry_after=30))
    nvidia = Recorder("nvidia", ProviderError("nvidia", "rate limited", status_code=429, retryable=True))
    gemini = Recorder("gemini")
    _wire(monkeypatch, groq=groq, nvidia=nvidia, gemini=gemini)
    first = await router.complete([{"role": "user", "content": "one"}], turn="a")
    second = await router.complete([{"role": "user", "content": "two"}], turn="b")
    assert first.provider == second.provider == "gemini"
    assert nvidia.calls == 1                                    # the second request did not pay for NVIDIA again


@pytest.mark.asyncio
async def test_a_bad_nvidia_key_is_benched_too(monkeypatch):
    nvidia = Recorder("nvidia", ProviderError("nvidia", "authentication failed (HTTP 401)", status_code=401))
    _wire(monkeypatch, groq=Recorder("groq", ProviderError("groq", "x", status_code=429, retryable=True, retry_after=30)),
          nvidia=nvidia, gemini=Recorder("gemini"))
    await router.complete([{"role": "user", "content": "one"}], turn="a")
    await router.complete([{"role": "user", "content": "two"}], turn="b")
    assert nvidia.calls == 1


@pytest.mark.asyncio
async def test_ollama_answers_only_when_every_cloud_provider_failed(monkeypatch):
    down = lambda name: Recorder(name, ProviderError(name, "busy", status_code=503, retryable=True))  # noqa: E731
    ollama = Recorder("ollama")
    _wire(monkeypatch, groq=down("groq"), nvidia=down("nvidia"), gemini=down("gemini"), ollama=ollama)
    result = await router.complete([{"role": "user", "content": "hi"}], turn="t3")
    assert result.provider == "ollama" and ollama.calls == 1


@pytest.mark.asyncio
async def test_ollama_is_never_called_while_a_cloud_provider_works(monkeypatch):
    ollama = Recorder("ollama")
    _wire(monkeypatch, groq=Recorder("groq"), nvidia=Recorder("nvidia"), gemini=Recorder("gemini"), ollama=ollama)
    for i in range(3):
        await router.complete([{"role": "user", "content": str(i)}], turn=f"t{i}")
    assert ollama.calls == 0


@pytest.mark.asyncio
async def test_everything_down_including_ollama_raises_one_clear_error(monkeypatch):
    down = lambda name: Recorder(name, ProviderError(name, "busy", status_code=503, retryable=True))  # noqa: E731
    _wire(monkeypatch, groq=down("groq"), nvidia=down("nvidia"), gemini=down("gemini"), ollama=down("ollama"))
    with pytest.raises(LLMError, match="All LLM providers failed"):
        await router.complete([{"role": "user", "content": "hi"}], turn="t4")


# ------------------------------------------------------------------ the Ollama client
def _ollama(monkeypatch, handler, **kw):
    s = router.get_settings()
    monkeypatch.setattr(s, "ollama_host", "http://ollama.test:11434", raising=False)
    monkeypatch.setattr(s, "ollama_num_ctx", 8192, raising=False)
    return ollama_client.chat(kw.pop("messages", [{"role": "user", "content": "hi"}]), kw.pop("tools", None),
                              model=kw.pop("model", "qwen3:4b"), transport=httpx.MockTransport(handler), **kw)


@pytest.mark.asyncio
async def test_ollama_request_sets_context_no_think_and_tools(monkeypatch):
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), body=json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hello!"}, "prompt_eval_count": 40, "eval_count": 5})

    result = await _ollama(monkeypatch, handler, messages=[{"role": "system", "content": "You are JARVIS."}, {"role": "user", "content": "hi"}],
                           tools=[TOOL])
    body = seen["body"]
    assert seen["url"] == "http://ollama.test:11434/api/chat"
    assert body["stream"] is False and body["think"] is False and body["tools"] == [TOOL]
    assert body["options"]["num_ctx"] == 8192
    assert body["messages"][0]["content"].endswith("/no_think")          # Qwen3's soft switch
    assert (result.provider, result.content, result.usage["total_tokens"]) == ("ollama", "Hello!", 45)


@pytest.mark.asyncio
async def test_ollama_tool_history_uses_objects_and_tool_names(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Sunny."}})

    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "provider_meta": {"sig": "x"},
                                                              "function": {"name": "get_weather", "arguments": '{"city": "Chennai"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": '{"temp": 31}'},
    ]
    await _ollama(monkeypatch, handler, messages=messages, tools=[TOOL])
    sent = [m for m in seen["body"]["messages"] if m["role"] != "system"]   # Qwen3 gets a /no_think system line
    assert sent[1]["tool_calls"] == [{"function": {"name": "get_weather", "arguments": {"city": "Chennai"}}}]
    assert sent[2] == {"role": "tool", "content": '{"temp": 31}', "tool_name": "get_weather"}


@pytest.mark.asyncio
async def test_ollama_tool_calls_are_parsed_and_think_blocks_removed(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "<think>hmm</think>Checking.",
                                                      "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Pune"}}}]}})

    result = await _ollama(monkeypatch, handler, tools=[TOOL])
    assert result.content == "Checking."
    assert [(c.name, c.arguments, c.id) for c in result.tool_calls] == [("get_weather", {"city": "Pune"}, "ollama-0")]


@pytest.mark.asyncio
async def test_ollama_not_running_is_a_retryable_provider_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderError) as info:
        await _ollama(monkeypatch, handler)
    assert info.value.retryable and "not running" in str(info.value)


@pytest.mark.asyncio
async def test_ollama_missing_model_says_how_to_pull_it(monkeypatch):
    with pytest.raises(ProviderError, match="ollama pull qwen3:4b") as info:
        await _ollama(monkeypatch, lambda request: httpx.Response(404, json={"error": "model not found"}))
    assert info.value.status_code == 404 and not info.value.retryable


@pytest.mark.asyncio
async def test_ollama_model_without_thinking_support_is_asked_again_without_it(monkeypatch):
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "\"llama3.2\" does not support thinking"})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    result = await _ollama(monkeypatch, handler, model="llama3.2")
    assert result.content == "ok" and len(bodies) == 2 and "think" not in bodies[1]
    assert not bodies[0]["messages"][0]["content"].endswith("/no_think")  # the soft switch is Qwen3-only


@pytest.mark.asyncio
async def test_ollama_empty_reply_counts_as_a_failure(monkeypatch):
    from backend.llm import EmptyCompletionError

    with pytest.raises(EmptyCompletionError):
        await _ollama(monkeypatch, lambda request: httpx.Response(200, json={"message": {"role": "assistant", "content": ""}}))


@pytest.mark.parametrize("raw,expected", [
    ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
    ("localhost:11434", "http://localhost:11434"),
    ("0.0.0.0:11434", "http://127.0.0.1:11434"),
    ("http://box:11434/", "http://box:11434"),
])
def test_ollama_address_is_tolerant(raw, expected):
    assert ollama_client.base_url(raw) == expected


# ------------------------------------------------------------------ the NVIDIA client
class _FakeOpenAI:
    """Stands in for AsyncOpenAI; ``outcome`` is a completion or an exception to raise."""
    outcome = None
    seen: dict = {}

    def __init__(self, **kwargs):
        type(self).seen = {"init": kwargs}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        type(self).seen["request"] = request
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    async def close(self):
        pass


def _completion(content="", calls=()):
    message = SimpleNamespace(content=content, tool_calls=[
        SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=a)) for i, (n, a) in enumerate(calls)])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


@pytest.mark.asyncio
async def test_nvidia_client_posts_to_nim_and_parses_tool_calls(monkeypatch):
    monkeypatch.setattr(nvidia_client, "AsyncOpenAI", _FakeOpenAI)
    _FakeOpenAI.outcome = _completion("", [("get_weather", '{"city": "Chennai"}')])
    result = await nvidia_client.chat([{"role": "user", "content": "weather"}], [TOOL], model="openai/gpt-oss-20b", api_key="k")
    assert _FakeOpenAI.seen["init"]["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert _FakeOpenAI.seen["request"]["model"] == "openai/gpt-oss-20b" and _FakeOpenAI.seen["request"]["tool_choice"] == "auto"
    assert (result.provider, result.tool_calls[0].name, result.tool_calls[0].arguments) == ("nvidia", "get_weather", {"city": "Chennai"})


@pytest.mark.asyncio
async def test_nvidia_client_maps_401_and_429(monkeypatch):
    import openai

    monkeypatch.setattr(nvidia_client, "AsyncOpenAI", _FakeOpenAI)
    request = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
    _FakeOpenAI.outcome = openai.AuthenticationError("bad", response=httpx.Response(401, request=request, json={"error": {"message": "bad"}}), body=None)
    with pytest.raises(ProviderError, match="NVIDIA_API_KEY") as info:
        await nvidia_client.chat([{"role": "user", "content": "hi"}], None, model="m", api_key="k")
    assert info.value.status_code == 401 and not info.value.retryable

    _FakeOpenAI.outcome = openai.RateLimitError("slow", response=httpx.Response(429, request=request, headers={"retry-after": "7"},
                                                                                json={"error": {"message": "slow"}}), body=None)
    with pytest.raises(ProviderError) as info:
        await nvidia_client.chat([{"role": "user", "content": "hi"}], None, model="m", api_key="k")
    assert info.value.status_code == 429 and info.value.retryable and info.value.retry_after == 7.0
