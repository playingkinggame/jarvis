"""Groq chat-completions client (OpenAI-compatible API).

Groq is the primary provider.  Errors are normalised into ``ProviderError`` so
the router can decide whether to fall back to Gemini.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    RateLimitError,
)

from backend.config import GROQ_REQUEST_TIMEOUT_SECONDS, get_settings
from backend.llm import (
    EmptyCompletionError,
    InvalidToolCallError,
    LLMResult,
    MissingToolError,
    ProviderError,
    ToolCall,
)
from backend.llm import history
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

PROVIDER = "groq"
BASE_URL = "https://api.groq.com/openai/v1"

#: Groq's message when the model calls a tool that was not in ``request.tools``.
_MISSING_TOOL_RE = re.compile(
    r"attempted to call tool [\\'\"]*([A-Za-z0-9_\-]+)[\\'\"]* which was not in request\.tools"
)


def missing_tool_name(text: str) -> str | None:
    """Return the tool named in Groq's "not in request.tools" error, if any."""
    match = _MISSING_TOOL_RE.search(text or "")
    return match.group(1) if match else None


def _retry_after(exc: Exception) -> float | None:
    """Read Groq's ``retry-after`` header as seconds (or an HTTP date)."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(str(raw).strip()))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(str(raw))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _error_body(exc: Exception) -> tuple[str, dict[str, Any]]:
    """Extract Groq's raw error text and parsed JSON object."""
    response = getattr(exc, "response", None)
    text = str(getattr(response, "text", "") or getattr(exc, "body", "") or "")
    data: dict[str, Any] = {}
    if response is not None:
        try:
            parsed = response.json()
            if isinstance(parsed, dict):
                data = parsed
        except (TypeError, ValueError):
            pass
    if not data:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                data = parsed
        except (TypeError, ValueError):
            pass
    return text, data


def _error_reason(exc: Exception) -> str:
    """Return Groq's short, redacted error message."""
    text, data = _error_body(exc)
    error = data.get("error") if isinstance(data.get("error"), dict) else data
    message = ""
    if isinstance(error, dict):
        message = str(error.get("message") or error.get("type") or "").strip()
    if not message:
        message = " ".join(text.strip().split())
    message = " ".join(message.split())
    if len(message) > 300:
        message = message[:297].rstrip() + "..."
    return redact_secrets(message)


def _status_message(status_code: int, reason: str = "") -> str:
    """Return a short, non-sensitive description of an HTTP status."""
    detail = f": {reason}" if reason else ""
    if status_code == 401:
        return "authentication failed (HTTP 401) - check GROQ_API_KEY"
    if status_code == 403:
        return f"access denied (HTTP 403){detail}"
    if status_code == 404:
        return f"model or endpoint not found (HTTP 404){detail or ' - check GROQ_MODEL'}"
    if status_code == 429:
        return f"rate limited (HTTP 429){detail}"
    if status_code >= 500:
        return f"provider error (HTTP {status_code}){detail}"
    return f"request rejected (HTTP {status_code}){detail}"


def _reasoning_effort(model: str) -> str:
    """Configured reasoning effort, only for models that support it (gpt-oss)."""
    if "gpt-oss" not in (model or "").lower():
        return ""
    try:
        effort = str(get_settings().groq_reasoning_effort or "").strip().lower()
    except Exception:  # pragma: no cover - settings must never block a request
        return ""
    return effort if effort in {"low", "medium", "high"} else ""


async def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    model: str,
    api_key: str,
    temperature: float = 0.2,
    timeout: float = GROQ_REQUEST_TIMEOUT_SECONDS,
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> LLMResult:
    """Run one chat completion against Groq.

    Args:
        messages: OpenAI wire-format messages.  Provider-private fields
            (Gemini thought signatures) are stripped first.
        tools: OpenAI-style tool schemas, or ``None``/empty for no tools.
        model: Groq model identifier.
        api_key: Groq API key (never logged).
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.
        json_mode: Request a JSON object (Gemini gets the same contract).
        response_schema: Accepted for provider parity; Groq uses JSON mode only.

    Raises:
        ProviderError: On authentication, rate limiting, transport or 5xx
            failures.
        EmptyCompletionError: When the model returns neither text nor tools.
        InvalidToolCallError: When tool arguments are not a JSON object.
    """
    del response_schema
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=BASE_URL,
        timeout=timeout,
        max_retries=0,
    )
    request: dict[str, Any] = {
        "model": model,
        "messages": history.strip_private(messages),
        "temperature": temperature,
    }
    if tools:
        request["tools"] = tools
        request["tool_choice"] = "auto"
    if json_mode:
        request["response_format"] = {"type": "json_object"}
    effort = _reasoning_effort(model)
    if effort:
        # gpt-oss thinks by default; "low" answers faster and spends far fewer
        # completion tokens against the per-minute budget.
        request["extra_body"] = {"reasoning_effort": effort}

    try:
        completion = await client.chat.completions.create(**request)
    except RateLimitError as exc:
        text, _data = _error_body(exc)
        logger.warning(
            "Groq HTTP 429 response body: %s", redact_secrets(text or "<empty>")
        )
        raise ProviderError(
            PROVIDER,
            _status_message(429, _error_reason(exc)),
            status_code=429,
            retryable=True,
            retry_after=_retry_after(exc),
        ) from exc
    except APITimeoutError as exc:
        raise ProviderError(PROVIDER, "request timed out", retryable=True) from exc
    except APIConnectionError as exc:
        raise ProviderError(PROVIDER, "connection failed", retryable=True) from exc
    except APIStatusError as exc:
        status_code = int(getattr(exc, "status_code", 0) or 0)
        text, _data = _error_body(exc)
        logger.warning(
            "Groq HTTP %s response body: %s",
            status_code,
            redact_secrets(text or "<empty>"),
        )
        if status_code == 400:
            missing = missing_tool_name(f"{text} {_error_reason(exc)}")
            if missing:
                raise MissingToolError(
                    PROVIDER, missing, _status_message(400, _error_reason(exc))
                ) from exc
        raise ProviderError(
            PROVIDER,
            _status_message(status_code, _error_reason(exc)),
            status_code=status_code or None,
            retryable=status_code >= 500 or status_code == 429,
            retry_after=_retry_after(exc) if status_code == 429 else None,
        ) from exc
    except OpenAIError as exc:
        raise ProviderError(PROVIDER, f"SDK error: {type(exc).__name__}") from exc
    finally:
        try:
            await client.close()
        except Exception:  # pragma: no cover - closing must never mask results
            logger.debug("Failed to close Groq client", exc_info=True)

    choices = getattr(completion, "choices", None) or []
    if not choices:
        raise EmptyCompletionError(PROVIDER, "Groq returned no choices")
    message = choices[0].message
    content = (getattr(message, "content", None) or "").strip()

    tool_calls: list[ToolCall] = []
    for raw_call in getattr(message, "tool_calls", None) or []:
        function = getattr(raw_call, "function", None)
        name = (getattr(function, "name", None) or "").strip()
        raw_arguments = getattr(function, "arguments", None) or "{}"
        if not name:
            raise InvalidToolCallError(PROVIDER, "Groq returned a tool call without a name")
        try:
            arguments = json.loads(raw_arguments)
        except (TypeError, ValueError) as exc:
            raise InvalidToolCallError(
                PROVIDER, "Groq returned a tool call with malformed JSON arguments"
            ) from exc
        if not isinstance(arguments, dict):
            raise InvalidToolCallError(
                PROVIDER, "Groq returned tool arguments that are not an object"
            )
        tool_calls.append(
            ToolCall(
                id=str(getattr(raw_call, "id", "") or f"groq-{len(tool_calls)}"),
                name=name,
                arguments=arguments,
            )
        )

    if not content and not tool_calls:
        raise EmptyCompletionError(PROVIDER)

    usage: dict[str, Any] = {}
    raw_usage = getattr(completion, "usage", None)
    if raw_usage is not None:
        try:
            usage = raw_usage.model_dump()
        except AttributeError:
            usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}

    return LLMResult(
        content=content,
        tool_calls=tool_calls,
        provider=PROVIDER,
        model=model,
        usage=usage,
    )
