"""Local Ollama chat client: the "never fully dead" last fallback (text only, no quotas, nothing leaves the PC).

Uses Ollama's native ``/api/chat`` rather than its OpenAI-compatible endpoint because only the native one lets us
set the context window (``num_ctx``; Ollama's default would silently cut JARVIS's long prompt) and turn off
"thinking" (which makes small Qwen3 models slow).  Screenshots are never sent here: the desktop pointer
always uses Gemini.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from backend.config import get_settings
from backend.llm import (
    EmptyCompletionError,
    InvalidToolCallError,
    LLMResult,
    ProviderError,
    ToolCall,
)
from backend.llm import history

logger = logging.getLogger(__name__)

PROVIDER = "ollama"
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)


def base_url(host: str | None = None) -> str:
    """The server address.  OLLAMA_HOST is also Ollama's own bind setting, so ``host:port`` and 0.0.0.0 are tolerated."""
    raw = (host if host is not None else get_settings().ollama_host or "").strip().rstrip("/") or "127.0.0.1:11434"
    if "://" not in raw:
        raw = "http://" + raw
    return raw.replace("//0.0.0.0", "//127.0.0.1")


def to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI wire-format messages -> Ollama's: tool-call arguments are objects, tool results carry ``tool_name``."""
    out: list[dict[str, Any]] = []
    for message in history.strip_private(messages):
        role = message.get("role")
        item: dict[str, Any] = {"role": role, "content": message.get("content") or ""}
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments or "{}")
                    except ValueError:
                        arguments = {}
                calls.append({"function": {"name": function.get("name") or "", "arguments": arguments or {}}})
            item["tool_calls"] = calls
        elif role == "tool" and message.get("name"):
            item["tool_name"] = message["name"]
        out.append(item)
    return out


def _no_think(messages: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    """Qwen3's soft switch: appended to the system prompt so a 4B model answers fast instead of rambling."""
    if "qwen3" not in (model or "").lower():
        return messages
    patched = [dict(m) for m in messages]
    for item in patched:
        if item.get("role") == "system":
            item["content"] = f"{item.get('content') or ''}\n/no_think"
            return patched
    return [{"role": "system", "content": "/no_think"}, *patched]


def _error(exc_status: int, text: str, model: str) -> ProviderError:
    if exc_status == 404:
        return ProviderError(PROVIDER, f"model '{model}' not found - run: ollama pull {model}", status_code=404)
    reason = " ".join((text or "").split())[:200]
    return ProviderError(
        PROVIDER,
        f"request rejected (HTTP {exc_status}){': ' + reason if reason else ''}",
        status_code=exc_status,
        retryable=exc_status >= 500,
    )


async def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    model: str,
    api_key: str = "",
    temperature: float = 0.2,
    timeout: float | None = None,
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LLMResult:
    """Run one chat completion on the local Ollama server (same contract as the other clients)."""
    del api_key, response_schema                      # Ollama needs no key
    settings = get_settings()
    seconds = float(timeout or settings.ollama_timeout_seconds)
    payload: dict[str, Any] = {
        "model": model,
        "messages": _no_think(to_ollama_messages(messages), model),
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "num_ctx": int(settings.ollama_num_ctx)},
    }
    if tools:
        payload["tools"] = tools
    if json_mode:
        payload["format"] = "json"

    data: dict[str, Any] = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(seconds, connect=3.0), transport=transport) as client:
        for attempt in (1, 2):
            try:
                response = await client.post(f"{base_url()}/api/chat", json=payload)
            except httpx.ConnectError as exc:
                raise ProviderError(
                    PROVIDER, "Ollama is not running (start the Ollama app, or clear OLLAMA_MODEL)", retryable=True
                ) from exc
            except httpx.TimeoutException as exc:
                raise ProviderError(PROVIDER, "request timed out (model still loading?)", retryable=True) from exc
            except httpx.HTTPError as exc:
                raise ProviderError(PROVIDER, f"connection failed ({type(exc).__name__})", retryable=True) from exc
            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise ProviderError(PROVIDER, "Ollama sent an unreadable reply", retryable=True) from exc
                break
            if response.status_code == 400 and attempt == 1 and "think" in response.text.lower():
                payload.pop("think", None)             # a model without thinking support: ask again without it
                continue
            raise _error(response.status_code, response.text, model)

    message = data.get("message") or {}
    content = _THINK_BLOCK.sub("", message.get("content") or "").strip()
    tool_calls: list[ToolCall] = []
    for raw_call in message.get("tool_calls") or []:
        function = raw_call.get("function") or {}
        name = (function.get("name") or "").strip()
        arguments = function.get("arguments") or {}
        if not name:
            raise InvalidToolCallError(PROVIDER, "Ollama returned a tool call without a name")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except ValueError as exc:
                raise InvalidToolCallError(PROVIDER, "Ollama returned malformed tool arguments") from exc
        if not isinstance(arguments, dict):
            raise InvalidToolCallError(PROVIDER, "Ollama returned tool arguments that are not an object")
        tool_calls.append(ToolCall(id=f"ollama-{len(tool_calls)}", name=name, arguments=arguments))

    if not content and not tool_calls:
        raise EmptyCompletionError(PROVIDER)

    prompt, output = int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)
    usage = {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output}
    return LLMResult(content=content, tool_calls=tool_calls, provider=PROVIDER, model=model, usage=usage)
