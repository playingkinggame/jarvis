"""Provider-neutral conversation history.

One OpenAI-style history is the source of truth for both providers.  Gemini's
thought signatures are kept per tool call under
``tool_call["provider_meta"]["gemini"]`` so they can be re-attached to the exact
same ``functionCall`` part, and stripped again before a Groq request.

Gemini only validates signatures for the *current turn* (everything after the
last real user message).  A tool call made by Groq, an old session or after a
restart has no signature, so that turn is flattened into plain text turns
instead of sending a ``functionCall`` Gemini would reject with HTTP 400.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

#: Key in an OpenAI tool-call dict that carries provider-private fields.
PRIVATE_KEY = "provider_meta"
GEMINI_KEY = "gemini"
SIGNATURE_KEY = "thoughtSignature"

#: Google documents this dummy value for function calls replayed from another
#: model.  It is a last resort (it degrades reasoning) and only used when
#: GEMINI_USE_DUMMY_SIGNATURE is switched on.
DUMMY_SIGNATURE = "skip_thought_signature_validator"

#: How much of one tool result is kept when a turn is flattened to text.
TOOL_RESULT_CHARS = 1500


def function_of(call: Any) -> Mapping[str, Any] | None:
    """Return the ``function`` object of an OpenAI tool call, if any."""
    if not isinstance(call, Mapping):
        return None
    function = call.get("function")
    return function if isinstance(function, Mapping) else None


def arguments_of(call: Any) -> dict[str, Any]:
    """Return a tool call's arguments as a dict, accepting JSON strings."""
    function = function_of(call)
    raw = function.get("arguments") if function else None
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {"raw": raw[:200]}
        if isinstance(parsed, Mapping):
            return dict(parsed)
    return {}


def signature(call: Any) -> str:
    """Return the stored Gemini signature for one tool call, or ``""``."""
    if not isinstance(call, Mapping):
        return ""
    meta = call.get(PRIVATE_KEY)
    if not isinstance(meta, Mapping):
        return ""
    gemini = meta.get(GEMINI_KEY)
    if not isinstance(gemini, Mapping):
        return ""
    return str(gemini.get(SIGNATURE_KEY) or "")


def meta_for(signature_value: str) -> dict[str, Any]:
    """Build the private metadata block for one Gemini tool call."""
    return {GEMINI_KEY: {SIGNATURE_KEY: signature_value}} if signature_value else {}


def call_meta(call: Mapping[str, Any]) -> dict[str, Any]:
    """Return the private metadata block of a tool call (never None)."""
    meta = call.get(PRIVATE_KEY) if isinstance(call, Mapping) else None
    return dict(meta) if isinstance(meta, Mapping) else {}


def text_of(content: Any) -> str:
    """Flatten string or OpenAI multi-part content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
            elif isinstance(part, str):
                chunks.append(part)
        return "\n".join(chunks)
    return "" if content is None else str(content)


def clip(text: Any, limit: int = TOOL_RESULT_CHARS) -> str:
    """Collapse whitespace and cap a tool result before it becomes a text turn."""
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def tool_calls(message: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the usable tool calls of an assistant message."""
    stored = message.get("tool_calls") if isinstance(message, Mapping) else None
    calls = stored if isinstance(stored, list) else []
    return [call for call in calls if function_of(call) is not None]


def turn_start(messages: Sequence[Mapping[str, Any]]) -> int:
    """Index of the most recent real user message (the current turn begins here)."""
    for index in range(len(messages) - 1, -1, -1):
        if str(messages[index].get("role") or "") == "user":
            return index
    return 0


def unsigned_calls(messages: Sequence[Mapping[str, Any]]) -> int:
    """How many tool calls in the current turn arrived without a signature."""
    start = turn_start(messages)
    count = 0
    for message in messages[start:]:
        if str(message.get("role") or "") != "assistant":
            continue
        for call in tool_calls(message):
            if not signature(call):
                count += 1
    return count


def needs_flattening(messages: Sequence[Mapping[str, Any]]) -> bool:
    """True when Gemini would reject the current turn for a missing signature."""
    return unsigned_calls(messages) > 0


def flatten_lines(name: str, arguments: Mapping[str, Any] | str) -> str:
    """One plain-text line describing a tool call the model made."""
    if isinstance(arguments, str):
        payload = arguments.strip() or "{}"
        if len(payload) > 600:
            payload = payload[:597] + "..."
    else:
        payload = json.dumps(dict(arguments or {}), ensure_ascii=False, sort_keys=True, default=str)
        if len(payload) > 600:
            payload = payload[:597] + "..."
    return f"I called {name} with {payload}"


def flatten_result(name: str, content: Any) -> str:
    """One plain-text line describing a tool result."""
    return f"Tool result for {name}: {clip(content)}"


def strip_private(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy a history without provider-private fields (safe for Groq)."""
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        item = copy.deepcopy(dict(message))
        item.pop(PRIVATE_KEY, None)
        calls = item.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                if isinstance(call, dict):
                    call.pop(PRIVATE_KEY, None)
        cleaned.append(item)
    return cleaned


def estimated_tokens(messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None = None) -> int:
    """Cheap token estimate (~4 characters per token) for budget decisions."""
    try:
        body = json.dumps(list(messages), ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        body = str(messages)
    estimate = max(1, len(body) // 4)
    if tools:
        try:
            estimate += max(1, len(json.dumps(list(tools), ensure_ascii=False, default=str)) // 4)
        except (TypeError, ValueError):
            estimate += 200
    return estimate


def trim_to_budget(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int,
    keep_tool_groups: bool = True,
) -> list[dict[str, Any]]:
    """Drop the oldest messages until the estimate fits ``max_tokens``.

    With ``keep_tool_groups`` an assistant tool call stays with its results;
    a group that does not fit is dropped whole rather than split.
    """
    items = list(messages)
    if estimated_tokens(items) <= max_tokens:
        return items
    start = 0
    while start < len(items) - 1 and estimated_tokens(items[start:]) > max_tokens:
        start += 1
        if keep_tool_groups:
            # Never begin on a tool result: it would be an orphan.
            while start < len(items) - 1 and str(items[start].get("role") or "") == "tool":
                start += 1
    return items[start:]
