"""Provider router: Groq first, then NVIDIA, Gemini and (last) a local Ollama model.

Order is Groq -> NVIDIA NIM -> Gemini -> Ollama; a provider without a key (Ollama: without
``OLLAMA_MODEL``) is simply left out.  The router never substitutes a different model: it uses
``GROQ_MODEL``, ``NVIDIA_MODEL``, ``GEMINI_MODEL`` and ``OLLAMA_MODEL`` exactly as configured.  A failed primary attempt (rate limit,
timeout, 5xx, empty completion or unusable tool call) is logged and retried on
the fallback provider.

Three rules keep a turn alive when Groq is rate limited:

* a request that would push Groq past ~85% of ``GROQ_TPM_LIMIT`` never leaves
  the machine - the turn continues on Gemini;
* a 429 asking for more than two seconds is not slept on: Groq goes on cooldown
  and Gemini answers immediately;
* a Gemini model that just failed (503, 429, timeout) is benched for
  ``MODEL_COOLDOWN_SECONDS``: later turns go straight to the healthy model
  instead of paying the timeout again;
* a deterministic Gemini error (400/401/403/404) is never replayed against the
  sibling Gemini model, because it would fail identically.  Only 429/5xx and
  timeouts move to the backup model.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from backend import observability
from backend.config import (
    GEMINI_REQUEST_TIMEOUT_SECONDS,
    GROQ_REQUEST_TIMEOUT_SECONDS,
    NVIDIA_REQUEST_TIMEOUT_SECONDS,
    get_settings,
)
from backend.llm import LLMError, LLMNotConfigured, LLMResult, MissingToolError, ProviderError
from backend.llm import gemini_client, groq_client, history, nvidia_client, ollama_client

logger = logging.getLogger(__name__)

#: Groq is skipped while this much of its per-minute budget is already used.
BUDGET_RATIO = 0.85
#: A 429 retry hint at or below this is waited out once; longer hints are not.
RETRY_WAIT_CEILING = 2.0
#: Assumed cooldown when a 429 carries no usable retry hint.
DEFAULT_COOLDOWN_SECONDS = 10.0
#: Once a turn falls back to Gemini, later steps of that turn stay there.
STICKY_SECONDS = 120.0
#: When every provider was skipped, Groq's minute window is waited out up to this long.
FORCE_WAIT_CEILING = 4.0
#: Deterministic provider errors: retrying another model of the same vendor is useless.
DETERMINISTIC_STATUS = frozenset({400, 401, 403, 404, 422})
#: Providers that are skipped for a while after a failure even when they have no sibling model.
_SOLO_BENCH = frozenset({"nvidia", "ollama"})
#: A key or model problem will fail the same way next time, so the provider is benched even when not "retryable".
_CONFIG_FAILURE_STATUS = frozenset({401, 403, 404})
#: Per-request timeout by provider (local Ollama may need to load the model first; it reads its own setting).
_TIMEOUTS = {"groq": GROQ_REQUEST_TIMEOUT_SECONDS, "nvidia": NVIDIA_REQUEST_TIMEOUT_SECONDS}


@dataclass
class RouterState:
    """Observable router state exposed through ``/api/status``."""

    active_provider: str | None = None
    active_model: str | None = None
    last_fallback_reason: str | None = None
    last_error: str | None = None
    successful_calls: int = 0
    fallback_calls: int = 0
    last_latency_ms: int = 0
    error_log: list[str] = field(default_factory=list)


_state = RouterState()

ProviderCall = Callable[..., Awaitable[LLMResult]]

#: Looks up the OpenAI-style schema of a registered tool by name.
ToolLookup = Callable[[str], "dict[str, Any] | None"]

#: Rolling (timestamp, tokens) pairs for Groq's per-minute budget.
_token_events: deque[tuple[float, int]] = deque()
#: Groq is not called again before this timestamp.
_groq_cooldown_until = 0.0
#: The provider that already answered this turn (sticky until the turn ends).
_sticky: dict[str, Any] = {"provider": "", "model": "", "until": 0.0, "turn": ""}
#: (provider, model) -> timestamp until which that model is skipped after a failure.
_model_down_until: dict[tuple[str, str], float] = {}


def router_state() -> RouterState:
    """Return the mutable router state (read-only by convention)."""
    return _state


def reset_router_state() -> None:
    """Reset counters, budget, cooldown and stickiness (used by tests)."""
    global _groq_cooldown_until
    _state.active_provider = None
    _state.active_model = None
    _state.last_fallback_reason = None
    _state.last_error = None
    _state.successful_calls = 0
    _state.fallback_calls = 0
    _state.last_latency_ms = 0
    _state.error_log.clear()
    _token_events.clear()
    _model_down_until.clear()
    _groq_cooldown_until = 0.0
    _sticky.update({"provider": "", "model": "", "until": 0.0, "turn": ""})


def _bench_model(provider: str, model: str) -> None:
    """Skip this model for a while after an overload, rate limit or timeout."""
    seconds = float(getattr(get_settings(), "model_cooldown_seconds", 45) or 45)
    _model_down_until[(provider, model)] = time.time() + seconds
    logger.warning("%s/%s benched for %.0fs", provider, model, seconds)


def _model_bench_remaining(provider: str, model: str) -> float:
    """Seconds this model is still benched (0 when healthy)."""
    until = _model_down_until.get((provider, model), 0.0)
    return max(0.0, until - time.time())


def _healthy_sibling_exists(provider: str, model: str) -> bool:
    """True when another configured model of this provider is not benched."""
    return any(
        name == provider and mdl != model and _model_bench_remaining(name, mdl) <= 0
        for name, mdl, _key, _call in _attempts()
    )


def _attempts() -> list[tuple[str, str, str, ProviderCall]]:
    """Build the ordered provider attempts that have credentials."""
    settings = get_settings()
    groq: list[tuple[str, str, str, ProviderCall]] = []
    gemini: list[tuple[str, str, str, ProviderCall]] = []
    nvidia: list[tuple[str, str, str, ProviderCall]] = []
    ollama: list[tuple[str, str, str, ProviderCall]] = []
    if settings.groq_api_key:
        groq.append(("groq", settings.groq_model, settings.groq_api_key, groq_client.chat))
    if getattr(settings, "nvidia_api_key", ""):
        nvidia.append(("nvidia", settings.nvidia_model, settings.nvidia_api_key, nvidia_client.chat))
    if getattr(settings, "ollama_model", ""):
        # Local and keyless: always the very last resort, so it only runs when every cloud provider has failed.
        ollama.append(("ollama", settings.ollama_model, "", ollama_client.chat))
    if settings.gemini_api_key:
        gemini.append(("gemini", settings.gemini_model, settings.gemini_api_key, gemini_client.chat))
        backup = (settings.gemini_fallback_model or "").strip()
        if backup and backup != settings.gemini_model:
            gemini.append(("gemini", backup, settings.gemini_api_key, gemini_client.chat))
    primary = getattr(settings, "llm_primary", None) or "groq"
    if str(primary).strip().lower() == "gemini":
        return gemini + groq + nvidia + ollama
    return groq + nvidia + gemini + ollama


def _describe_failure(error: LLMError) -> str:
    """Return a compact, already-redacted error description."""
    if isinstance(error, ProviderError):
        message = str(error)
        status = ""
        if error.status_code and f"HTTP {error.status_code}" not in message:
            status = f" (HTTP {error.status_code})"
        return f"{error.provider}: {message}{status}"
    return str(error) or type(error).__name__


def _tokens_used(now: float | None = None) -> int:
    """Tokens estimated for Groq in the rolling last minute."""
    now = time.time() if now is None else now
    while _token_events and now - _token_events[0][0] > 60.0:
        _token_events.popleft()
    return sum(tokens for _ts, tokens in _token_events)


def _record_tokens(tokens: int) -> None:
    """Remember one Groq request's size for the rolling budget."""
    if tokens > 0:
        _token_events.append((time.time(), int(tokens)))


def _cooldown_seconds() -> float:
    """Seconds left on Groq's cooldown (0 when it may be called)."""
    return max(0.0, _groq_cooldown_until - time.time())


def retry_hint() -> int | None:
    """Seconds until the owner could sensibly retry, for a friendly message."""
    remaining = _cooldown_seconds()
    return max(1, int(remaining + 0.5)) if remaining > 0 else None


def _sticky_provider(turn: str | None) -> str:
    """The provider already chosen for this turn, if still valid."""
    provider = str(_sticky.get("provider") or "")
    if not provider:
        return ""
    if turn and _sticky.get("turn") and str(_sticky.get("turn")) != str(turn):
        return ""
    if time.time() > float(_sticky.get("until") or 0):
        return ""
    return provider


def _remember_sticky(provider: str, model: str, turn: str | None) -> None:
    """Keep the rest of this turn on Gemini after it has already answered."""
    _sticky.update(
        {
            "provider": provider,
            "model": model,
            "until": time.time() + STICKY_SECONDS,
            "turn": str(turn or ""),
        }
    )


def _clear_sticky(turn: str | None = None) -> None:
    """Forget this turn's stickiness (a skip or failure is not a reason to keep it)."""
    current = str(_sticky.get("turn") or "")
    if turn and current and current != str(turn):
        return
    _sticky.update({"provider": "", "model": "", "until": 0.0, "turn": ""})


def _skip_reason(provider: str, model: str, estimate: int, turn: str | None) -> str:
    """Why this provider must not be called right now (``""`` when it may).

    Stickiness only protects a turn that has *already* switched to Gemini: it
    keeps Groq out, never Gemini.  A Groq answer must not pin the turn to Groq,
    because a later budget/cooldown skip would then leave no provider at all.
    """
    sticky = _sticky_provider(turn)
    if provider == "groq" and sticky and sticky != "groq":
        return f"sticky {sticky}"      # this turn already moved on: do not spend Groq tokens again
    if provider != "groq":
        benched = _model_bench_remaining(provider, model)
        # NVIDIA and Ollama can always be benched: other providers (and the force round) still exist.
        if benched > 0 and (provider in _SOLO_BENCH or _healthy_sibling_exists(provider, model)):
            return f"benched {benched:.0f}s"
        return ""
    remaining = _cooldown_seconds()
    if remaining > 0:
        return f"cooldown {remaining:.0f}s"
    limit = max(100, int(get_settings().groq_tpm_limit))
    used = _tokens_used()
    if used + estimate > int(limit * BUDGET_RATIO):
        return f"token budget {used + estimate}/{limit}"
    return ""


def _budget_wait(estimate: int) -> float:
    """Seconds until the oldest Groq usage expires enough to fit ``estimate``."""
    cooldown = _cooldown_seconds()
    limit = max(100, int(get_settings().groq_tpm_limit))
    cap = int(limit * BUDGET_RATIO)
    now = time.time()
    used = _tokens_used(now)
    if used + estimate <= cap:
        return cooldown
    freed = 0
    for ts, tokens in list(_token_events):
        freed += tokens
        if used - freed + estimate <= cap:
            return max(cooldown, ts + 60.0 - now)
    return max(cooldown, 60.0)


def _ordered_attempts(
    attempts: list[tuple[str, str, str, ProviderCall]], sticky: str
) -> list[tuple[str, str, str, ProviderCall]]:
    """Put the provider this turn already switched to (Gemini, NVIDIA, Ollama) first; otherwise keep order."""
    if sticky and sticky != "groq":
        return [item for item in attempts if item[0] == sticky] + [
            item for item in attempts if item[0] != sticky
        ]
    return list(attempts)


def _next_target(
    queue: list[tuple[str, str, str, ProviderCall]],
    gemini_stopped: bool,
    estimate: int = 0,
    turn: str | None = None,
) -> str:
    """Name the provider the turn will really try after this skip.

    Providers that would themselves be skipped (for example a second Gemini
    model after a deterministic error) are not offered as the replacement.
    """
    for provider, model, _key, _call in queue:
        if gemini_stopped and provider == "gemini":
            continue
        if estimate and _skip_reason(provider, model, estimate, turn):
            continue
        return f"{provider}/{model}"
    return ""


def _log_skip(provider: str, model: str, reason: str, estimate: int, target: str) -> None:
    """One visible skip line that also names what is used instead."""
    fields: dict[str, Any] = {"reason": reason}
    if target:
        fields["using"] = target
    _log_attempt(provider, model, "SKIPPED", **fields)
    suffix = f" -> using {target}" if target else ""
    if provider == "groq" and reason.startswith("token budget"):
        limit = max(100, int(get_settings().groq_tpm_limit))
        used = _tokens_used()
        logger.warning(
            "Groq token budget: used %d + request %d of limit %d (%.0f%% cap)%s",
            used,
            estimate,
            limit,
            BUDGET_RATIO * 100,
            suffix,
        )
    logger.warning("LLM %s SKIPPED %s%s", provider, reason, suffix)


def _force_candidates(
    skipped: list[tuple[str, str, str, ProviderCall]],
    attempted: set[tuple[str, str]],
    gemini_stopped: bool,
) -> list[tuple[str, str, str, ProviderCall]]:
    """Skipped providers worth force-trying before reporting that everything failed.

    A skip (budget, cooldown, stickiness) is not a failure.  Gemini goes first:
    it has no token budget and is the intended fallback when Groq is skipped.
    """
    pool = [item for item in skipped if (item[0], item[1]) not in attempted]
    if gemini_stopped:
        # A deterministic Gemini error would fail identically on the sibling.
        pool = [item for item in pool if not (item[0] == "gemini" and item[2] == "deterministic error")]
    if not pool:
        return []
    return [item for item in pool if item[0] == "gemini"] + [item for item in pool if item[0] != "gemini"]


def _log_attempt(
    provider: str,
    model: str,
    status: str,
    *,
    seconds: float | None = None,
    **fields: Any,
) -> None:
    """One visible ``[API] LLM`` line per attempt: never secrets or prompts."""
    observability.log_api(
        "LLM",
        f"{provider}/{model}",
        status=status,
        seconds=seconds,
        **fields,
    )


async def complete(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    temperature: float = 0.2,
    tool_lookup: ToolLookup | None = None,
    turn: str | None = None,
    json_mode: bool = False,
) -> LLMResult:
    """Run a completion with automatic Groq -> NVIDIA -> Gemini -> local Ollama fallback.

    Args:
        messages: OpenAI wire-format conversation, including tool results.
        tools: OpenAI-style tool schemas available for this turn.
        temperature: Sampling temperature passed to the provider.
        tool_lookup: Optional ``name -> schema`` lookup.  When a provider says
            the model called a registered tool that was not sent, the router
            adds that tool to the request and retries the same provider once
            instead of failing the turn.
        turn: Identifier for one user turn.  A turn that already answered on
            Gemini finishes on Gemini instead of spending Groq tokens again.
        json_mode: Ask the provider for a JSON object (same contract on both).

    Returns:
        The normalized completion, with ``provider``, ``model`` and
        ``fallback_used`` populated.

    Raises:
        LLMNotConfigured: If neither provider has an API key.
        LLMError: If every configured provider fails.
    """
    attempts = _attempts()
    if not attempts:
        raise LLMNotConfigured(
            "No LLM provider is configured. Set GROQ_API_KEY, NVIDIA_API_KEY and/or GEMINI_API_KEY "
            "(or OLLAMA_MODEL for a local model) in .env."
        )

    settings = get_settings()
    estimate = history.estimated_tokens(messages, tools)
    request_tools: list[dict[str, Any]] = list(tools or [])
    tool_count = len(request_tools)
    log = logger.info if tool_count <= 12 else logger.debug
    log(
        "LLM request: providers=%s tools=%d estimate=%d tokens",
        [name for name, _, _, _ in attempts],
        tool_count,
        estimate,
    )

    failures: list[str] = []
    primary_failure: str | None = None
    first_provider = attempts[0][0]
    gemini_stopped = False
    skipped: list[tuple[str, str, str, ProviderCall]] = []
    attempted: set[tuple[str, str]] = set()
    force_round = False

    queue = _ordered_attempts(attempts, _sticky_provider(turn))
    while True:
        if not queue:
            if not force_round:
                # A skip is not a failure: try every skipped provider once
                # before raising, with Gemini first when Groq was skipped for
                # budget.
                candidates = _force_candidates(skipped, attempted, gemini_stopped)
                if candidates:
                    force_round = True
                    queue = candidates
                    logger.warning(
                        "LLM all candidates skipped; force-trying %s",
                        [f"{item[0]}/{item[1]}" for item in candidates],
                    )
                    continue
                if not attempted:
                    logger.error(
                        "router bug: no provider attempted skip_reasons=%s",
                        [f"{item[0]}/{item[1]}: {item[2]}" for item in skipped],
                    )
                    # Defensive last resort: one real attempt, bypassing the skip.
                    force_round = True
                    queue = [attempts[0]]
                    continue
            break
        provider, model, api_key, call = queue.pop(0)
        key = (provider, model)
        if key in attempted:
            continue
        if gemini_stopped and provider == "gemini":
            _log_attempt(provider, model, "SKIPPED", reason="deterministic error")
            skipped.append((provider, model, "deterministic error", call))
            continue
        if not force_round:
            skip = _skip_reason(provider, model, estimate, turn)
            if skip:
                # If the sticky provider itself cannot answer, stickiness dies
                # with it so the next provider in order is allowed to run.
                if _sticky_provider(turn) == provider:
                    _clear_sticky(turn)
                target = _next_target(queue, gemini_stopped, estimate, turn)
                _log_skip(provider, model, skip, estimate, target)
                skipped.append((provider, model, skip, call))
                continue
        else:
            logger.warning("LLM force-trying skipped provider=%s model=%s", provider, model)
            if provider == "groq":
                # Nothing else can answer: wait (briefly) for Groq's minute
                # window to free up instead of failing the turn.
                pause = min(_budget_wait(estimate), FORCE_WAIT_CEILING)
                if pause > 0:
                    logger.warning("Groq budget: waiting %.1fs for the window", pause)
                    await asyncio.sleep(pause)

        attempted.add(key)
        retried_429 = False
        healed: set[str] = set()
        while True:
            started = time.perf_counter()
            extra: dict[str, Any] = {}
            if json_mode:
                extra["json_mode"] = True
            try:
                result = await call(
                    messages,
                    request_tools,
                    model=model,
                    api_key=api_key,
                    temperature=temperature,
                    timeout=_timeout_for(provider),
                    **extra,
                )
            except LLMError as exc:
                # Self-healing: the model asked for a real tool the per-message
                # selector left out.  Add it and retry this provider once.
                if isinstance(exc, MissingToolError) and tool_lookup is not None:
                    name = exc.tool_name
                    schema = tool_lookup(name) if name not in healed else None
                    if schema is not None:
                        healed.add(name)
                        request_tools.append(schema)
                        tool_count = len(request_tools)
                        logger.warning(
                            "%s called tool %s that was not sent; adding it and retrying",
                            provider,
                            name,
                        )
                        continue

                # A short rate-limit window is worth one wait; a long one is
                # not, so Groq goes on cooldown and Gemini answers instead.
                if (
                    provider == "groq"
                    and isinstance(exc, ProviderError)
                    and exc.status_code == 429
                ):
                    delay = exc.retry_after
                    if (
                        not retried_429
                        and delay is not None
                        and 0 < float(delay) <= RETRY_WAIT_CEILING
                    ):
                        retried_429 = True
                        logger.warning("Groq rate limited; retrying once after %.2fs", delay)
                        await asyncio.sleep(float(delay))
                        continue
                    _set_cooldown(delay)

                # Only a final failure is charged to the rolling budget: a
                # healed retry or a short 429 wait must not be counted twice.
                if provider == "groq":
                    _record_tokens(estimate)

                reason = _describe_failure(exc)
                failures.append(reason)
                _state.last_error = reason
                _state.error_log.append(reason)
                del _state.error_log[:-20]
                if provider == first_provider and len(attempts) > 1:
                    primary_failure = reason
                retryable = bool(getattr(exc, "retryable", False))
                if provider == "gemini":
                    # A failed Gemini turn is no longer a reason to keep Groq out.
                    _clear_sticky(turn)
                    if retryable:
                        # Overloaded / rate limited / timed out: let the backup
                        # model answer the next turns without waiting again.
                        _bench_model(provider, model)
                    if not retryable:
                        # Same request, same model: the sibling would fail the same way.
                        gemini_stopped = True
                elif provider in _SOLO_BENCH:
                    _clear_sticky(turn)
                    if retryable or getattr(exc, "status_code", None) in _CONFIG_FAILURE_STATUS:
                        _bench_model(provider, model)
                microseconds = time.perf_counter() - started
                _log_attempt(
                    provider,
                    model,
                    "FAILED",
                    seconds=microseconds,
                    code=getattr(exc, "status_code", None),
                    retryable="yes" if retryable else "no",
                    tools=tool_count,
                )
                logger.warning(
                    "LLM provider failed provider=%s model=%s retryable=%s error=%s",
                    provider,
                    model,
                    retryable,
                    reason,
                )
                break

            latency_ms = int((time.perf_counter() - started) * 1000)
            result.latency_ms = latency_ms
            result.fallback_used = provider != first_provider
            _state.active_provider = provider
            _state.active_model = model
            _state.last_latency_ms = latency_ms
            _state.successful_calls += 1
            _state.last_error = None
            _model_down_until.pop((provider, model), None)
            if result.fallback_used:
                _state.fallback_calls += 1
                _state.last_fallback_reason = primary_failure
            if provider == "groq":
                total = int((result.usage or {}).get("total_tokens") or estimate)
                _record_tokens(total)
                _clear_sticky(turn)
            else:
                # Only Gemini is sticky: the rest of the turn stays here instead
                # of ping-ponging back to a possibly exhausted Groq.
                _remember_sticky(provider, model, turn)
            _log_attempt(
                provider,
                model,
                "OK",
                seconds=latency_ms / 1000,
                fallback="yes" if result.fallback_used else "",
                flattened="yes" if result.flattened else "",
                tools=tool_count,
            )
            logger.info(
                "LLM answered provider=%s model=%s fallback=%s latency_ms=%d tool_calls=%d",
                provider,
                model,
                result.fallback_used,
                latency_ms,
                len(result.tool_calls),
            )
            return result

    if not attempted:
        logger.error(
            "router bug: no provider attempted skip_reasons=%s",
            [f"{item[0]}/{item[1]}: {item[2]}" for item in skipped],
        )
    if len(attempts) > 1 and primary_failure:
        _state.last_fallback_reason = primary_failure
    detail = failures or [f"{item[0]}/{item[1]}: {item[2]}" for item in skipped]
    raise LLMError("All LLM providers failed: " + "; ".join(detail))


def _timeout_for(provider: str) -> float | None:
    """Seconds to wait for one provider; ``None`` lets the Ollama client use its own (longer) setting."""
    if provider == "ollama":
        return None
    return _TIMEOUTS.get(provider, GEMINI_REQUEST_TIMEOUT_SECONDS)


def _set_cooldown(delay: float | None) -> None:
    """Park Groq until its retry hint (or a sane default) has passed."""
    global _groq_cooldown_until
    try:
        seconds = float(delay) if delay is not None else DEFAULT_COOLDOWN_SECONDS
    except (TypeError, ValueError):
        seconds = DEFAULT_COOLDOWN_SECONDS
    seconds = max(1.0, min(seconds, 300.0))
    _groq_cooldown_until = max(_groq_cooldown_until, time.time() + seconds)
    logger.warning("Groq on cooldown for %.0fs", seconds)


def friendly_failure(error: BaseException, *, retry_in: int | None = None) -> str:
    """One short sentence for the owner; raw provider text stays in the log."""
    if isinstance(error, LLMNotConfigured):
        return "No AI provider is configured. Add GROQ_API_KEY, NVIDIA_API_KEY or GEMINI_API_KEY to .env."
    wait = f" Try again in about {retry_in}s." if retry_in else " Try again in a moment."
    return "The AI providers are busy right now." + wait


def current_provider() -> str | None:
    """Return the provider that answered most recently, if any."""
    return _state.active_provider
