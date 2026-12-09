"""NVIDIA NIM chat client (OpenAI-compatible API, free tier at https://build.nvidia.com).

The third provider after Groq: roughly 10,000 free requests per day per model, so it takes over when Groq's
per-minute or per-day budget is used up.  Errors are normalised into ``ProviderError`` like every other client.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    RateLimitError,
)

from backend.config import NVIDIA_REQUEST_TIMEOUT_SECONDS
from backend.llm import (
    EmptyCompletionError,
    InvalidToolCallError,
    LLMResult,
    ProviderError,
    ToolCall,
)
from backend.llm import history
from backend.llm.groq_client import _error_body, _error_reason, _retry_after
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

PROVIDER = "nvidia"
BASE_URL = "https://integrate.api.nvidia.com/v1"


def _status_message(status_code: int, reason: str = "") -> str:
    detail = f": {reason}" if reason else ""
    if status_code == 401:
        return "authentication failed (HTTP 401) - check NVIDIA_API_KEY"
    if status_code == 403:
        return f"access denied (HTTP 403){detail}"
    if status_code == 404:
        return f"model or endpoint not found (HTTP 404){detail or ' - check NVIDIA_MODEL'}"
    if status_code == 429:
        return f"rate limited (HTTP 429){detail}"
    if status_code >= 500:
        return f"provider error (HTTP {status_code}){detail}"
    return f"request rejected (HTTP {status_code}){detail}"


async def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    model: str,
    api_key: str,
    temperature: float = 0.2,
    timeout: float = NVIDIA_REQUEST_TIMEOUT_SECONDS,
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> LLMResult:
    """Run one chat completion against NVIDIA NIM (same contract as ``groq_client.chat``)."""
    del response_schema
    client = AsyncOpenAI(api_key=api_key, base_url=BASE_URL, timeout=timeout, max_retries=0)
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

    try:
        completion = await client.chat.completions.create(**request)
    except RateLimitError as exc:
        text, _data = _error_body(exc)
        logger.warning("NVIDIA HTTP 429 response body: %s", redact_secrets(text or "<empty>"))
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
        logger.warning("NVIDIA HTTP %s response body: %s", status_code, redact_secrets(text or "<empty>"))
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
            logger.debug("Failed to close NVIDIA client", exc_info=True)

    choices = getattr(completion, "choices", None) or []
    if not choices:
        raise EmptyCompletionError(PROVIDER, "NVIDIA returned no choices")
    message = choices[0].message
    content = (getattr(message, "content", None) or "").strip()

    tool_calls: list[ToolCall] = []
    for raw_call in getattr(message, "tool_calls", None) or []:
        function = getattr(raw_call, "function", None)
        name = (getattr(function, "name", None) or "").strip()
        raw_arguments = getattr(function, "arguments", None) or "{}"
        if not name:
            raise InvalidToolCallError(PROVIDER, "NVIDIA returned a tool call without a name")
        try:
            arguments = json.loads(raw_arguments)
        except (TypeError, ValueError) as exc:
            raise InvalidToolCallError(PROVIDER, "NVIDIA returned a tool call with malformed JSON arguments") from exc
        if not isinstance(arguments, dict):
            raise InvalidToolCallError(PROVIDER, "NVIDIA returned tool arguments that are not an object")
        tool_calls.append(
            ToolCall(id=str(getattr(raw_call, "id", "") or f"nvidia-{len(tool_calls)}"), name=name, arguments=arguments)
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

    return LLMResult(content=content, tool_calls=tool_calls, provider=PROVIDER, model=model, usage=usage)
