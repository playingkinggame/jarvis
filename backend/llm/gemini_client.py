"""Gemini generateContent client built on httpx.

Gemini is the automatic fallback provider.  The module converts OpenAI-style
messages and tool schemas into Gemini's REST dialect and normalises responses
back into ``LLMResult``.

Gemini 3.x rejects OpenAI's sampling fields (``temperature``, ``top_p`` and
``top_k``), so those values are deliberately not sent.  The optional thinking
level uses only the values Gemini 3.x supports: ``low``, ``medium``, ``high``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from backend.config import (
    GEMINI_CONNECT_TIMEOUT_SECONDS,
    GEMINI_REQUEST_TIMEOUT_SECONDS,
    LLM_REQUEST_TIMEOUT_SECONDS,
    get_settings,
)
from backend.llm import (
    EmptyCompletionError,
    InvalidToolCallError,
    LLMResult,
    ProviderError,
    ToolCall,
)
from backend.llm import history
from backend.llm.tool_schemas import sanitize_gemini_schema, to_gemini_tools
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

PROVIDER = "gemini"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_THINKING_LEVELS = frozenset({"low", "medium", "high"})


_content_text = history.text_of


def _dummy_signature_enabled() -> bool:
    """Whether the documented dummy signature may replace flattening."""
    try:
        return bool(get_settings().gemini_use_dummy_signature)
    except Exception:  # pragma: no cover - settings must never block a request
        return False


def _append_content(contents: list[dict[str, Any]], role: str, parts: list[dict[str, Any]]) -> None:
    """Append non-empty parts, merging consecutive contents with the same role.

    Gemini requires alternating ``user``/``model`` turns.  OpenAI histories can
    contain empty assistant messages or several consecutive tool messages, so
    empty turns are dropped and same-role parts are merged.
    """
    parts = [part for part in parts if part]
    if not parts:
        return
    if contents and contents[-1].get("role") == role:
        contents[-1]["parts"].extend(parts)
        return
    contents.append({"role": role, "parts": parts})


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Accept dicts or JSON strings for function call arguments."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise InvalidToolCallError(PROVIDER, "Gemini returned malformed tool arguments") from exc
        if isinstance(parsed, Mapping):
            return dict(parsed)
    raise InvalidToolCallError(PROVIDER, "Gemini returned tool arguments that are not an object")


def _function_part(call: Mapping[str, Any], signature: str) -> dict[str, Any]:
    """Build one ``functionCall`` part, re-attaching the stored signature."""
    function = history.function_of(call) or {}
    part: dict[str, Any] = {
        "functionCall": {
            "name": str(function.get("name") or "").strip(),
            "args": _parse_arguments(function.get("arguments")),
        }
    }
    if signature:
        part[history.SIGNATURE_KEY] = signature
    return part


def build_payload(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    *,
    temperature: float = 0.2,
    thinking_level: str | None = None,
    force_flatten: bool = False,
    json_mode: bool = False,
    response_schema: Mapping[str, Any] | None = None,
    dummy_signature: bool | None = None,
) -> dict[str, Any]:
    """Convert OpenAI-style messages and tools into a Gemini request body.

    ``temperature`` is accepted for router compatibility but is intentionally
    ignored: Gemini 3.x rejects or ignores sampling controls.

    Tool history is provider neutral.  ``functionCall`` / ``functionResponse``
    parts are only emitted when the call carries the signature Gemini returned
    for it; a call made by Groq (or restored after a restart) has none, so its
    assistant/tool messages become plain text instead of a rejected request.
    """
    del temperature
    if dummy_signature is None:
        dummy_signature = _dummy_signature_enabled()

    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []
    #: (call id, name, real) for the calls awaiting their tool result.
    pending: list[tuple[str, str, bool]] = []
    results: list[Mapping[str, Any]] = []

    def flush() -> None:
        """Emit buffered tool results, in call order, as one user turn."""
        if not results:
            return
        real = bool(pending) and pending[0][2]
        if real:
            by_id = {str(item.get("tool_call_id") or ""): item for item in results}
            by_name: dict[str, Mapping[str, Any]] = {}
            for item in results:
                by_name.setdefault(str(item.get("name") or ""), item)
            parts: list[dict[str, Any]] = []
            for call_id, name, _flag in pending:
                matched = by_id.get(call_id) or by_name.get(name)
                if matched is None and len(results) == 1:
                    matched = results[0]
                text = _content_text(matched.get("content")) if matched else ""
                parts.append(
                    {"functionResponse": {"name": name, "response": {"result": text}}}
                )
            _append_content(contents, "user", parts)
        else:
            names = [name for _cid, name, _flag in pending]
            for index, item in enumerate(results):
                name = str(item.get("name") or "") or (
                    names[min(index, len(names) - 1)] if names else "tool_result"
                )
                _append_content(
                    contents,
                    "user",
                    [{"text": history.flatten_result(name, item.get("content"))}],
                )
        results.clear()

    for message in messages:
        role = str(message.get("role", "user"))
        if role in {"system", "developer"}:
            text = _content_text(message.get("content"))
            if text:
                system_texts.append(text)
            continue

        if role == "tool":
            results.append(message)
            continue

        flush()
        pending = []

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            text = _content_text(message.get("content"))
            if text:
                parts.append({"text": text})
            calls = history.tool_calls(message)
            # Google validates the first functionCall of every step in the
            # current turn; a parallel call after it needs no signature.
            first_signed = bool(calls) and bool(history.signature(calls[0]))
            keep_real = bool(calls) and not force_flatten and (first_signed or dummy_signature)
            for call in calls:
                name = str((history.function_of(call) or {}).get("name") or "").strip()
                if not name:
                    continue
                if keep_real:
                    stored = history.signature(call)
                    parts.append(
                        _function_part(call, stored or (history.DUMMY_SIGNATURE if dummy_signature else ""))
                    )
                else:
                    parts.append({"text": history.flatten_lines(name, history.arguments_of(call))})
                pending.append((str(call.get("id") or ""), name, keep_real))
            _append_content(contents, "model", parts)
            continue

        text = _content_text(message.get("content"))
        if text:
            _append_content(contents, "user", [{"text": text}])

    flush()

    # Gemini requires at least one user turn and does not accept an empty
    # contents list, even when the caller only provided a system prompt.
    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Hello"}]}]
    elif contents[0].get("role") != "user":
        # Gemini expects the conversation to start with the user.
        contents.insert(0, {"role": "user", "parts": [{"text": "Hello"}]})

    payload: dict[str, Any] = {"contents": contents}
    if system_texts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}

    config: dict[str, Any] = {}
    if thinking_level:
        level = thinking_level.strip().lower()
        if level not in _THINKING_LEVELS:
            raise ValueError("thinking_level must be low, medium or high")
        config["thinkingConfig"] = {"thinkingLevel": level}
    if json_mode:
        # Same contract as Groq's ``response_format=json_object``.
        config["responseMimeType"] = "application/json"
        if response_schema:
            config["responseSchema"] = sanitize_gemini_schema(response_schema)
    if config:
        payload["generationConfig"] = config

    gemini_tools = to_gemini_tools(tools or [])
    if gemini_tools:
        payload["tools"] = gemini_tools
    return payload


def _error_body(response: httpx.Response) -> tuple[str, Mapping[str, Any]]:
    """Return the raw response text and parsed error object when possible."""
    text = response.text or ""
    try:
        data = response.json()
    except ValueError:
        return text, {}
    return text, data if isinstance(data, Mapping) else {}


def _error_reason(data: Mapping[str, Any], raw_text: str = "") -> str:
    """Extract a short, redacted reason from a Gemini error response."""
    error = data.get("error") if isinstance(data.get("error"), Mapping) else data
    message = ""
    if isinstance(error, Mapping):
        message = str(error.get("message") or error.get("status") or "").strip()
    if not message:
        message = " ".join(raw_text.strip().split())
    message = " ".join(message.split())
    if len(message) > 300:
        message = message[:297].rstrip() + "..."
    return redact_secrets(message)


def _retry_delay(response: httpx.Response, default: float) -> float:
    """Read Gemini's retry-after hint, capped at five seconds."""
    raw = response.headers.get("retry-after")
    delay = default
    if raw:
        try:
            delay = float(raw.strip())
        except ValueError:
            try:
                when = parsedate_to_datetime(raw)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                delay = (when - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                delay = default
    return max(0.0, min(delay, 5.0))


def _status_message(status_code: int, reason: str = "") -> str:
    """Return a short, non-sensitive description of an HTTP status."""
    detail = f": {reason}" if reason else ""
    if status_code == 400:
        return f"request rejected (HTTP 400){detail}"
    if status_code == 401:
        return "authentication failed (HTTP 401) - check GEMINI_API_KEY"
    if status_code == 403:
        return "access denied (HTTP 403) - check API key permissions"
    if status_code == 404:
        return f"model not found (HTTP 404){detail or ' - check GEMINI_MODEL'}"
    if status_code == 429:
        return "rate limited (HTTP 429)"
    if status_code >= 500:
        return f"provider error (HTTP {status_code})"
    return f"request rejected (HTTP {status_code}){detail}"


def _parse_response(data: Mapping[str, Any], model: str) -> LLMResult:
    """Turn a Gemini response body into a normalized ``LLMResult``."""
    prompt_feedback = data.get("promptFeedback") or {}
    block_reason = prompt_feedback.get("blockReason") if isinstance(prompt_feedback, Mapping) else None
    if block_reason:
        raise ProviderError(PROVIDER, f"Prompt blocked by Gemini ({block_reason})")

    candidates = data.get("candidates") or []
    if not candidates:
        raise EmptyCompletionError(PROVIDER, "Gemini returned no candidates")

    candidate = candidates[0] if isinstance(candidates[0], Mapping) else {}
    parts = (candidate.get("content") or {}).get("parts") or []
    texts: list[str] = []
    tool_calls: list[ToolCall] = []

    for part in parts:
        if not isinstance(part, Mapping):
            continue
        if isinstance(part.get("text"), str) and part["text"].strip():
            texts.append(part["text"].strip())
        function_call = part.get("functionCall")
        if isinstance(function_call, Mapping):
            name = str(function_call.get("name") or "").strip()
            if not name:
                raise InvalidToolCallError(PROVIDER, "Gemini returned a tool call without a name")
            # The signature must come back in the exact part it arrived in.
            signature = str(part.get(history.SIGNATURE_KEY) or "").strip()
            tool_calls.append(
                ToolCall(
                    id=f"gemini-{len(tool_calls)}-{name}",
                    name=name,
                    arguments=_parse_arguments(function_call.get("args")),
                    provider_meta=history.meta_for(signature),
                )
            )

    content = "\n".join(texts).strip()
    if not content and not tool_calls:
        finish_reason = str(candidate.get("finishReason") or "unknown")
        if finish_reason.upper() in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT"}:
            raise ProviderError(PROVIDER, f"Gemini stopped the response ({finish_reason})")
        raise EmptyCompletionError(PROVIDER)

    usage: dict[str, Any] = {}
    raw_usage = data.get("usageMetadata")
    if isinstance(raw_usage, Mapping):
        usage = dict(raw_usage)

    return LLMResult(
        content=content,
        tool_calls=tool_calls,
        provider=PROVIDER,
        model=model,
        usage=usage,
    )


async def list_models(
    *,
    api_key: str,
    timeout: float = LLM_REQUEST_TIMEOUT_SECONDS,
) -> list[str]:
    """Return model names that support ``generateContent`` for this key."""
    headers = {"x-goog-api-key": api_key}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                f"{BASE_URL}/models",
                headers=headers,
                params={"pageSize": 1000},
            )
    except httpx.TimeoutException as exc:
        raise ProviderError(PROVIDER, "model list request timed out", retryable=True) from exc
    except httpx.RequestError as exc:
        raise ProviderError(PROVIDER, "model list connection failed", retryable=True) from exc

    if response.status_code >= 400:
        text, data = _error_body(response)
        reason = _error_reason(data, text)
        logger.warning(
            "Gemini model list HTTP %s: %s",
            response.status_code,
            redact_secrets(text),
        )
        raise ProviderError(
            PROVIDER,
            _status_message(response.status_code, reason),
            status_code=response.status_code,
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(PROVIDER, "Gemini returned a non-JSON model list") from exc
    names: list[str] = []
    models = data.get("models") if isinstance(data, Mapping) else None
    for item in models or []:
        if not isinstance(item, Mapping):
            continue
        methods = item.get("supportedGenerationMethods") or []
        if methods and "generateContent" not in methods:
            continue
        name = str(item.get("name") or "").strip()
        if name:
            names.append(name.removeprefix("models/"))
    return sorted(dict.fromkeys(names))


_SIGNATURE_HINT = "thought_signature"


def signature_problem(text: str) -> bool:
    """True when Gemini's 400 is about a missing or invalid thought signature."""
    lowered = (text or "").lower()
    return _SIGNATURE_HINT in lowered or "thought signature" in lowered


def _default_thinking_level() -> str | None:
    """The configured thinking level (``low`` by default: fast tool routing)."""
    try:
        level = str(get_settings().gemini_thinking_level or "").strip().lower()
    except Exception:  # pragma: no cover - settings must never block a request
        return None
    return level if level in _THINKING_LEVELS else None


def _thinking_problem(text: str) -> bool:
    """True when a 400 complains about the thinking configuration."""
    lowered = (text or "").lower()
    return "thinking" in lowered


def _timeouts(timeout: float) -> httpx.Timeout:
    """Short connect timeout, bounded read: a dead model must fail fast."""
    total = max(3.0, float(timeout))
    return httpx.Timeout(total, connect=min(GEMINI_CONNECT_TIMEOUT_SECONDS, total))


async def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    model: str,
    api_key: str,
    temperature: float = 0.2,
    timeout: float = GEMINI_REQUEST_TIMEOUT_SECONDS,
    thinking_level: str | None = None,
    force_flatten: bool = False,
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> LLMResult:
    """Run one generateContent call against Gemini.

    Failure handling is deliberately *fast*:

    * HTTP 503 / 429 are never slept on.  The error is raised at once (with its
      status code) so the router can park the model and answer from the sibling
      model immediately.  Retrying an overloaded model three times used to hold
      a turn for more than a minute.
    * 500 / 502 / 504 get a single 0.4s retry, because those are usually blips.
    * A tool history rejected for a missing thought signature is retried once
      with a flattened history (deterministic, so no other model is tried).
    * A 400 that complains about the thinking level is retried once without it,
      so an unsupported level on one model can never break the turn.

    Raises:
        ProviderError: On transport, HTTP, quota or blocked-prompt failures.
        EmptyCompletionError: When Gemini returns no usable content.
        InvalidToolCallError: When a function call is malformed.
    """
    url = f"{BASE_URL}/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "content-type": "application/json"}
    blips = {500, 502, 504}
    flattened = False
    level = _default_thinking_level() if thinking_level is None else (thinking_level or None)

    async def send(
        flatten: bool, think: str | None
    ) -> tuple[httpx.Response | None, ProviderError | None]:
        payload = build_payload(
            messages,
            tools,
            temperature=temperature,
            thinking_level=think,
            force_flatten=flatten,
            json_mode=json_mode,
            response_schema=response_schema,
        )
        async with httpx.AsyncClient(timeout=_timeouts(timeout)) as client:
            for attempt in range(2):
                try:
                    response = await client.post(url, headers=headers, json=payload)
                except httpx.TimeoutException:
                    return None, ProviderError(PROVIDER, "request timed out", retryable=True)
                except httpx.RequestError:
                    return None, ProviderError(PROVIDER, "connection failed", retryable=True)

                if response.status_code < 400:
                    return response, None

                status_code = response.status_code
                text, data = _error_body(response)
                reason = _error_reason(data, text)
                logger.warning(
                    "Gemini HTTP %s response body: %s",
                    status_code,
                    redact_secrets(text or "<empty>"),
                )
                if status_code in blips and attempt == 0:
                    await asyncio.sleep(_retry_delay(response, 0.4))
                    continue
                if status_code in blips or status_code in {429, 503}:
                    message = (
                        "Gemini is rate limited (HTTP 429)"
                        if status_code == 429
                        else "Gemini is temporarily unavailable"
                    )
                    return None, ProviderError(
                        PROVIDER,
                        message,
                        status_code=status_code,
                        retryable=True,
                        retry_after=_retry_delay(response, 0.0) or None,
                    )
                error = ProviderError(
                    PROVIDER,
                    _status_message(status_code, reason),
                    status_code=status_code,
                    retryable=False,
                )
                error.signature_problem = status_code == 400 and signature_problem(f"{text} {reason}")
                error.thinking_problem = status_code == 400 and _thinking_problem(f"{text} {reason}")
                return None, error
        return None, ProviderError(PROVIDER, "Gemini returned no response", retryable=True)

    response, error = await send(force_flatten, level)
    if error is not None and getattr(error, "thinking_problem", False) and level:
        logger.warning("Gemini %s rejected thinking level %r; retrying without it", model, level)
        level = None
        response, error = await send(force_flatten, None)
    if error is not None and getattr(error, "signature_problem", False) and not force_flatten:
        logger.warning("Gemini rejected the tool history for a missing thought signature; flattening it")
        flattened = True
        response, error = await send(True, level)
    if error is not None:
        raise error
    if response is None:  # pragma: no cover - send always returns one or the other
        raise ProviderError(PROVIDER, "Gemini returned no response")

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(PROVIDER, "Gemini returned a non-JSON response", retryable=True) from exc
    if not isinstance(data, Mapping):
        raise ProviderError(PROVIDER, "Gemini returned an unexpected payload", retryable=True)
    result = _parse_response(data, model)
    result.flattened = flattened or force_flatten or history.needs_flattening(messages)
    return result
