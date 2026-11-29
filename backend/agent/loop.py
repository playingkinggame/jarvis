"""Bounded tool-calling loop with confirmation gates.

The loop owns the conversation state for a session so a destructive call can be
paused, approved in the UI, and resumed without losing the pending tool results.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from sqlalchemy import select

from backend.agent import confirmations
from backend.agent.intent import detect_intent, select_tool_names
from backend.agent.tool_registry import (
    ToolContext,
    ToolResult,
    execute_tool,
    get_tool,
    needs_confirmation,
    tool_schema_by_name,
    tool_schemas,
)
from backend.config import get_settings
from backend.db import session_scope
from backend.events import publish_event
from backend.llm import LLMError, ToolCall
from backend.llm.prompts import build_memory_context, build_system_prompt
from backend.llm.router import complete
from backend.memory import action_log
from backend.memory import shared as shared_memory
from backend.models import UserMemory
from backend.pipeline.folder_inspect import inspect_project
from backend.schemas import PendingConfirmation, ToolCallOut
from backend.security import redact_secrets, redact_value

logger = logging.getLogger(__name__)

MAX_TOOL_CONTENT = 8_000
MAX_TOOL_ARGUMENTS = 2_000
SESSION_TTL_SECONDS = 2 * 60 * 60
MAX_CLIENT_MESSAGES = 16
MAX_MESSAGE_CHARS = 8_000
MAX_HISTORY_CHARS = 12_000

#: Destructive tools whose handler must run even in DRY_RUN so the job state and
#: local commit plan are correctly simulated by the publisher.
DRY_RUN_PASSTHROUGH = {"publish_job"}


class AgentSessionError(RuntimeError):
    """The chat session is unknown or has expired."""


@dataclass
class AgentRun:
    """The result of one user turn or confirmation resume."""

    session_id: str
    reply: str
    provider: str | None = None
    model: str | None = None
    tool_calls: list[ToolCallOut] = field(default_factory=list)
    pending: PendingConfirmation | None = None


@dataclass
class _Session:
    session_id: str
    messages: list[dict[str, Any]]
    pending_id: str | None = None
    pending_tool: str | None = None
    tool_calls_used: int = 0
    intent: str = "general"
    tool_names: list[str] = field(default_factory=list)
    previous_tools: list[str] = field(default_factory=list)
    recent_tools: list[str] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


@dataclass
class _Outcome:
    call: ToolCall
    result: ToolResult
    success: bool
    duration_ms: int


_SESSIONS: dict[str, _Session] = {}


def _prune_sessions() -> None:
    now = time.time()
    for session_id, state in list(_SESSIONS.items()):
        if now - state.updated_at > SESSION_TTL_SECONDS:
            confirmations.discard_for_session(session_id)
            _SESSIONS.pop(session_id, None)


def _memory_context() -> str:
    base = ""
    try:
        with session_scope() as session:
            rows = (
                session.execute(
                    select(UserMemory).order_by(UserMemory.updated_at.desc()).limit(30)
                )
                .scalars()
                .all()
            )
        entries = [
            (row.key, redact_secrets(row.value or "")[:2000])
            for row in rows
            if (row.value or "").strip()
        ]
        base = build_memory_context(entries)
    except Exception:  # pragma: no cover - memory must never block chat
        logger.debug("Could not load user memory", exc_info=True)
    # One memory: the hub injects facts, people and recent actions from both apps.
    shared_block = shared_memory.shared_context()
    if shared_block:
        return (base + "\n\n" if base else "") + shared_block
    return base


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep a short user/assistant history; the server owns tool messages."""
    usable: list[dict[str, Any]] = []
    for message in messages[-MAX_CLIENT_MESSAGES:]:
        role = str(message.get("role") or "")
        if role not in {"user", "assistant"}:
            continue
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        usable.append({"role": role, "content": content[:MAX_MESSAGE_CHARS]})
    if not usable or usable[-1]["role"] != "user":
        raise ValueError("The last message must be from the user")

    # Walk backwards so the latest turn survives the character budget.
    trimmed: list[dict[str, Any]] = []
    used = 0
    for message in reversed(usable):
        cost = len(message["content"])
        if trimmed and used + cost > MAX_HISTORY_CHARS:
            break
        trimmed.append(message)
        used += cost
    trimmed.reverse()
    return trimmed


def _recent_tool_names(messages: list[dict[str, Any]], limit: int = 6) -> list[str]:
    """Return tools referenced by the most recent messages."""
    names: list[str] = []
    for message in messages[-limit:]:
        role = str(message.get("role") or "")
        if role == "tool":
            name = str(message.get("name") or "").strip()
            if name and name not in names:
                names.append(name)
        elif role == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") if isinstance(call, dict) else None
                name = str((function or {}).get("name") or "").strip()
                if name and name not in names:
                    names.append(name)
    return names


def _message_groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group an assistant tool call with its following tool results."""
    groups: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        role = str(message.get("role") or "")
        if role == "tool":
            # An orphan tool result is invalid; drop it rather than start a
            # history with a tool message.
            index += 1
            continue
        if role == "assistant" and message.get("tool_calls"):
            group = [message]
            index += 1
            while index < len(messages) and messages[index].get("role") == "tool":
                group.append(messages[index])
                index += 1
            groups.append(group)
            continue
        groups.append([message])
        index += 1
    return groups


def trim_history(
    messages: list[dict[str, Any]],
    *,
    max_messages: int = MAX_CLIENT_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, Any]]:
    """Trim old turns without splitting tool calls from their results."""
    groups = _message_groups(messages)
    selected: list[list[dict[str, Any]]] = []
    count = 0
    chars = 0
    for group in reversed(groups):
        group_chars = sum(len(str(item.get("content") or "")) for item in group)
        if selected and (count + len(group) > max_messages or chars + group_chars > max_chars):
            break
        selected.append(group)
        count += len(group)
        chars += group_chars
    selected.reverse()
    flattened = [item for group in selected for item in group]
    while flattened and flattened[0].get("role") == "tool":
        flattened.pop(0)
    return flattened


def sanitize_tool_history(
    messages: list[dict[str, Any]],
    tool_names: set[str] | list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    """Drop incomplete or unknown tool-call groups before a provider call."""
    available = set(tool_names)
    cleaned: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        role = str(message.get("role") or "")
        if role == "tool":
            index += 1
            continue
        if role != "assistant" or not message.get("tool_calls"):
            cleaned.append(message)
            index += 1
            continue

        calls = [
            call
            for call in message.get("tool_calls") or []
            if isinstance(call, dict)
            and isinstance(call.get("function"), dict)
            and str(call["function"].get("name") or "") in available
        ]
        results: list[dict[str, Any]] = []
        index += 1
        while index < len(messages) and messages[index].get("role") == "tool":
            results.append(messages[index])
            index += 1

        by_id = {
            str(item.get("tool_call_id") or ""): item
            for item in results
            if item.get("tool_call_id")
        }
        matched: list[dict[str, Any]] = []
        complete = bool(calls) and len(calls) == len(message.get("tool_calls") or [])
        for call in calls:
            call_id = str(call.get("id") or "")
            result = by_id.pop(call_id, None) if call_id else None
            if result is None and not call_id:
                name = str((call.get("function") or {}).get("name") or "")
                result = next(
                    (item for item in results if str(item.get("name") or "") == name),
                    None,
                )
            if result is None:
                complete = False
                break
            matched.append(result)

        if not complete:
            # Keep any explanatory assistant text, but never a dangling call.
            content = str(message.get("content") or "").strip()
            if content:
                cleaned.append({"role": "assistant", "content": content})
            continue
        cleaned.append({**message, "tool_calls": calls})
        cleaned.extend(matched)
    return cleaned


def _assistant_payload(result: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": result.content or "",
        "tool_calls": [call.as_openai() for call in result.tool_calls],
    }


def _tool_content(outcome: _Outcome) -> str:
    payload: dict[str, Any] = {
        "ok": outcome.success,
        "summary": redact_secrets(outcome.result.summary)[:4000],
    }
    if outcome.result.data is not None:
        payload["data"] = redact_value(outcome.result.data)
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) > MAX_TOOL_CONTENT:
        payload["data"] = {"truncated": True, "original_chars": len(text)}
        text = json.dumps(payload, ensure_ascii=False, default=str)
    return text


def _view(outcome: _Outcome) -> ToolCallOut:
    safe_arguments = redact_value(outcome.call.arguments) if isinstance(outcome.call.arguments, dict) else {}
    if len(json.dumps(safe_arguments, default=str)) > MAX_TOOL_ARGUMENTS:
        safe_arguments = {"truncated": True}
    return ToolCallOut(id=outcome.call.id, name=outcome.call.name, arguments=safe_arguments)


def _record(state: _Session, outcome: _Outcome) -> None:
    state.messages.append(
        {
            "role": "tool",
            "tool_call_id": outcome.call.id,
            "name": outcome.call.name,
            "content": _tool_content(outcome),
        }
    )
    logger.info(
        "tool=%s success=%s duration_ms=%d",
        outcome.call.name,
        outcome.success,
        outcome.duration_ms,
    )
    _log_outcome(state, outcome)


def _log_outcome(state: _Session, outcome: _Outcome) -> None:
    """Persist the action and publish an activity event (best effort)."""
    spec = get_tool(outcome.call.name)
    arguments = outcome.call.arguments if isinstance(outcome.call.arguments, dict) else {}
    repo = outcome.result.repo or (str(arguments.get("repo") or "") or None)
    job_id = str(arguments.get("job_id") or "") or None
    try:
        action_log.log_action(
            outcome.call.name,
            spec.risk if spec else "read",
            inputs=arguments,
            result_summary=outcome.result.summary,
            repo=repo,
            success=outcome.success,
            error=None if outcome.success else outcome.result.summary,
            duration_ms=outcome.duration_ms,
            job_id=job_id,
            provider=None,
        )
    except Exception:  # pragma: no cover - logging must never break a turn
        logger.debug("Could not persist action", exc_info=True)

    level = "success" if outcome.success else "error"
    publish_event(
        f"{outcome.call.name}: {outcome.result.summary}",
        type="tool",
        level=level,
        repo=repo,
        job_id=job_id,
    )
    delivery = {
        "id": outcome.call.id,
        "name": outcome.call.name,
        "success": outcome.success,
        "summary": redact_secrets(outcome.result.summary)[:500],
    }
    try:
        from backend.memory.store import add_chat_turn

        add_chat_turn(
            state.session_id,
            "assistant",
            f"Tool {outcome.call.name}: {redact_secrets(outcome.result.summary)[:2000]}",
            tool_calls=[delivery],
        )
    except Exception:  # pragma: no cover - history is best effort
        logger.debug("Could not persist tool turn", exc_info=True)


def _error_outcome(call: ToolCall, message: str, started: float | None = None) -> _Outcome:
    elapsed = int((time.perf_counter() - started) * 1000) if started is not None else 0
    return _Outcome(
        call=call,
        result=ToolResult(summary=redact_secrets(message)[:2000]),
        success=False,
        duration_ms=elapsed,
    )


async def _execute_call(call: ToolCall, context: ToolContext) -> _Outcome:
    spec = get_tool(call.name)
    if spec is None:
        return _error_outcome(call, f"Unknown tool: {call.name}")
    if spec.risk == "destructive" and not context.confirmed:
        return _error_outcome(
            call,
            f"{call.name} requires the Approve button; a typed reply cannot confirm it.",
        )
    started = time.perf_counter()
    try:
        if context.dry_run and spec.risk != "read" and spec.name not in DRY_RUN_PASSTHROUGH:
            result = ToolResult(
                summary=f"DRY_RUN: {spec.name} was simulated; nothing changed.",
                data={"dry_run": True, "tool": spec.name},
            )
        else:
            result = await execute_tool(call.name, call.arguments, context)
    except Exception as exc:  # tools already map actionable failures
        message = redact_secrets(str(exc)) or type(exc).__name__
        logger.warning("tool=%s failed: %s", call.name, message[:400])
        return _error_outcome(call, message, started)
    return _Outcome(
        call=call,
        result=result,
        success=True,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )


def _create_pending(state: _Session, calls: list[ToolCall], index: int) -> PendingConfirmation:
    spec = get_tool(calls[index].name)
    if spec is None:  # pragma: no cover - guarded by caller
        raise AgentSessionError("Pending tool disappeared")
    remaining = [
        {"id": call.id, "name": call.name, "arguments": call.arguments}
        for call in calls[index:]
    ]
    pending = confirmations.create_pending(
        session_id=state.session_id,
        tool_name=spec.name,
        risk=spec.risk,
        arguments=calls[index].arguments,
        remaining_calls=remaining,
    )
    state.pending_id = pending.id
    state.pending_tool = pending.tool_name
    return confirmations.to_schema(pending)


async def _process_calls(
    state: _Session,
    calls: list[ToolCall],
    context: ToolContext,
) -> tuple[PendingConfirmation | None, list[ToolCallOut]]:
    executed: list[ToolCallOut] = []
    for index, call in enumerate(calls):
        spec = get_tool(call.name)
        if spec is None:
            outcome = _error_outcome(call, f"Unknown tool: {call.name}")
            _record(state, outcome)
            state.tool_calls_used += 1
            executed.append(_view(outcome))
            continue
        if needs_confirmation(spec.name):
            return _create_pending(state, calls, index), executed
        outcome = await _execute_call(call, context)
        _record(state, outcome)
        state.tool_calls_used += 1
        executed.append(_view(outcome))
    return None, executed


async def _continue(
    state: _Session,
    context: ToolContext,
    executed: list[ToolCallOut] | None = None,
) -> AgentRun:
    settings = get_settings()
    max_calls = settings.max_agent_tool_calls
    collected = list(executed or [])
    provider: str | None = None
    model: str | None = None

    for _ in range(max_calls + 2):
        last_user = next(
            (
                str(message.get("content") or "")
                for message in reversed(state.messages)
                if message.get("role") == "user"
            ),
            "",
        )
        recent_tools = _recent_tool_names(state.messages) or state.recent_tools
        pending = confirmations.get_pending(state.pending_id) if state.pending_id else None
        pending_tool = pending.tool_name if pending else state.pending_tool
        selection = {
            "recent_tools": recent_tools,
            "pending_tool": pending_tool,
            "previous_tools": state.previous_tools,
        }
        tool_names = select_tool_names(state.intent, last_user, **selection)
        state.tool_names = tool_names
        schemas = tool_schemas(state.intent, last_user, **selection)
        provider_messages = sanitize_tool_history(state.messages, tool_names)
        result = await complete(provider_messages, schemas, tool_lookup=tool_schema_by_name)
        provider, model = result.provider, result.model
        content = (result.content or "").strip()

        if not result.tool_calls:
            reply = content or "Done."
            state.messages.append({"role": "assistant", "content": reply})
            state.updated_at = time.time()
            return AgentRun(
                session_id=state.session_id,
                reply=reply,
                provider=provider,
                model=model,
                tool_calls=collected,
            )

        if state.tool_calls_used + len(result.tool_calls) > max_calls:
            reply = (
                content + "\n\n" if content else ""
            ) + (
                f"I reached the tool-call limit ({max_calls}) for this turn. "
                "Ask me to continue if you need more work done."
            )
            state.updated_at = time.time()
            return AgentRun(
                session_id=state.session_id,
                reply=reply,
                provider=provider,
                model=model,
                tool_calls=collected,
            )

        state.messages.append(_assistant_payload(result))
        pending, ran = await _process_calls(state, result.tool_calls, context)
        collected.extend(ran)
        if pending is not None:
            reply = (content + "\n\n" if content else "") + (
                f"Approval required before I continue: {pending.summary}"
            )
            state.updated_at = time.time()
            return AgentRun(
                session_id=state.session_id,
                reply=reply,
                provider=provider,
                model=model,
                tool_calls=collected,
                pending=pending,
            )

    state.updated_at = time.time()
    return AgentRun(
        session_id=state.session_id,
        reply=f"I stopped after reaching the tool-call limit ({max_calls}).",
        provider=provider,
        model=model,
        tool_calls=collected,
    )


async def _project_context(project_path: str | None) -> str:
    """Build a short, privacy-safe block describing the attached folder."""
    path = (project_path or "").strip()
    if not path:
        return ""
    try:
        info = await asyncio.to_thread(inspect_project, path, fetch=False)
    except Exception:  # pragma: no cover - context must never break a turn
        logger.debug("Could not inspect the attached project", exc_info=True)
        return ""
    if info["state"] == "invalid":
        return f"Attached project could not be inspected: {'; '.join(info.get('blocked') or [])}"
    repo = info.get("repo") or {}
    payload = {
        "path": info["path"],
        "name": info["name"],
        "state": info["state"],
        "repo": f"{repo.get('owner')}/{repo.get('name')}" if repo else None,
        "branch": repo.get("branch") if repo else None,
        "ahead": info["ahead"],
        "behind": info["behind"],
        "changed": [
            {"path": item["path"], "status": item["status"]}
            for item in (info.get("changed") or [])[:60]
        ],
        "changed_total": len(info.get("changed") or []),
        "blocked": info.get("blocked") or [],
        "warnings": info.get("warnings") or [],
    }
    return (
        "The user attached this local project (read-only context):\n"
        + json.dumps(payload, ensure_ascii=False, default=str)
        + "\nUse attach_project or project_status before answering fact questions. "
        "To push, call preview_publish and then publish_project (or push_changes); "
        "never create a duplicate for a linked folder and never force-push."
    )


async def run_agent(
    messages: list[dict[str, Any]],
    session_id: str | None = None,
    project_path: str | None = None,
) -> AgentRun:
    """Run one user turn through the bounded tool-calling loop."""
    _prune_sessions()
    cleaned = _clean_messages(messages)
    sid = (session_id or uuid4().hex).strip()
    previous = _SESSIONS.get(sid)
    previous_tools = list(previous.tool_names) if previous else []
    recent_tools = _recent_tool_names(previous.messages) if previous else _recent_tool_names(cleaned)
    pending = confirmations.pending_for_session(sid)
    pending_tool = pending.tool_name if pending else None
    confirmations.discard_for_session(sid)

    intent = detect_intent(cleaned[-1]["content"])
    system_prompt = build_system_prompt(memory_context=_memory_context())
    if intent.note:
        system_prompt += f"\n\nIntent hint: {intent.note}"
    project_block = await _project_context(project_path)
    if project_block:
        system_prompt += f"\n\n{project_block}"

    state = _Session(
        session_id=sid,
        messages=[{"role": "system", "content": system_prompt}, *cleaned],
        intent=intent.kind,
        previous_tools=previous_tools,
        recent_tools=recent_tools,
        pending_tool=pending_tool,
    )
    _SESSIONS[sid] = state
    context = ToolContext(session_id=sid, dry_run=get_settings().dry_run)
    return await _continue(state, context)


async def resolve_confirmation(
    session_id: str,
    confirmation_id: str,
    *,
    approve: bool,
    repo_name: str | None = None,
) -> AgentRun:
    """Approve or reject a pending destructive call and resume the loop."""
    _prune_sessions()
    state = _SESSIONS.get(session_id)
    if state is None:
        raise AgentSessionError("This chat session has expired. Send your request again.")
    if state.pending_id != confirmation_id:
        raise confirmations.ConfirmationNotFound("This confirmation is no longer pending.")
    pending = confirmations.get_pending(confirmation_id)
    if pending is None:
        raise confirmations.ConfirmationNotFound("This confirmation expired. Run the preview again.")
    if pending.session_id != session_id:
        raise confirmations.ConfirmationMismatch("This confirmation belongs to another session.")
    if approve and pending.tool_name == "delete_repo":
        expected = str(pending.arguments.get("repo") or "").strip()
        typed = (repo_name or "").strip()
        if not typed or typed.casefold() != expected.casefold():
            raise confirmations.ConfirmationMismatch(
                f"Type the repository name exactly ({expected}) to approve deletion."
            )
    pending = confirmations.pop_pending(confirmation_id)
    if pending is None:
        raise confirmations.ConfirmationNotFound("This confirmation expired. Run the preview again.")

    state.pending_id = None
    state.pending_tool = None
    calls = [
        ToolCall(
            id=str(item.get("id") or f"pending-{index}"),
            name=str(item.get("name") or ""),
            arguments=item.get("arguments") if isinstance(item.get("arguments"), dict) else {},
        )
        for index, item in enumerate(pending.remaining_calls)
    ]
    if not calls:
        raise confirmations.ConfirmationNotFound("The pending action is empty.")

    context = ToolContext(
        session_id=session_id,
        dry_run=get_settings().dry_run,
        confirmed=True,
    )
    executed: list[ToolCallOut] = []
    if approve:
        outcome = await _execute_call(calls[0], context)
    else:
        outcome = _error_outcome(
            calls[0], "The user declined this action. Do not retry it without asking."
        )
    _record(state, outcome)
    state.tool_calls_used += 1
    executed.append(_view(outcome))

    pending2, ran = await _process_calls(state, calls[1:], context)
    executed.extend(ran)
    if pending2 is not None:
        state.updated_at = time.time()
        return AgentRun(
            session_id=session_id,
            reply=f"Approval required before I continue: {pending2.summary}",
            tool_calls=executed,
            pending=pending2,
        )
    return await _continue(state, context, executed)
