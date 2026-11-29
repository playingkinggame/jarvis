"""Shared contracts for the LLM provider layer.

The package initialiser intentionally contains only data types and errors so
``router`` and the provider clients can import them without cycles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation requested by a model."""

    id: str
    name: str
    arguments: dict[str, Any]
    #: Provider-private fields (Gemini's thought signature lives here) that must
    #: survive a history round trip but are stripped before another provider.
    provider_meta: dict[str, Any] = field(default_factory=dict)

    def as_openai(self) -> dict[str, Any]:
        """Return the call in OpenAI ``tool_calls`` wire format."""
        import json

        call = {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }
        if self.provider_meta:
            call["provider_meta"] = json.loads(
                json.dumps(self.provider_meta, ensure_ascii=False, default=str)
            )
        return call


@dataclass
class LLMResult:
    """A normalized completion from either provider."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0
    fallback_used: bool = False
    #: True when the provider had to receive a flattened (text) tool history.
    flattened: bool = False


class LLMError(RuntimeError):
    """Base class for every LLM failure."""


class LLMNotConfigured(LLMError):
    """Raised when no provider API key is available."""


class ProviderError(LLMError):
    """A single provider failed; the router may fall back to the next one."""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class EmptyCompletionError(ProviderError):
    """The provider returned neither text nor a usable tool call."""

    def __init__(self, provider: str, message: str = "Provider returned an empty completion") -> None:
        super().__init__(provider, message, retryable=True)


class InvalidToolCallError(ProviderError):
    """The provider returned a tool call whose arguments are unusable."""

    def __init__(self, provider: str, message: str = "Provider returned an invalid tool call") -> None:
        super().__init__(provider, message, retryable=True)


class MissingToolError(ProviderError):
    """The model called a registered tool that was not sent with the request.

    Groq answers HTTP 400 ``tool_use_failed`` in that case.  The router can add
    the named tool to the request and retry instead of failing the whole turn.
    """

    def __init__(self, provider: str, tool_name: str, message: str = "") -> None:
        super().__init__(
            provider,
            message or f"model called tool '{tool_name}' which was not in the request",
            status_code=400,
            retryable=False,
        )
        self.tool_name = tool_name
