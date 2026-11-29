"""Assistant chat endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.agent import (
    AgentRun,
    AgentSessionError,
    resolve_confirmation,
    run_agent,
)
from backend.agent.confirmations import ConfirmationMismatch, ConfirmationNotFound
from backend.llm import LLMError, LLMNotConfigured
from backend.memory import store
from backend.schemas import ChatRequest, ChatResponse, ConfirmationRequest
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _to_response(run: AgentRun) -> ChatResponse:
    return ChatResponse(
        session_id=run.session_id,
        reply=run.reply,
        provider=run.provider,
        model=run.model,
        tool_calls=run.tool_calls,
        pending_confirmation=run.pending,
    )


def _persist(session_id: str, user_text: str | None, reply: str, provider: str | None) -> None:
    """Store chat turns so a reloaded page can restore the conversation."""
    try:
        if user_text:
            store.add_chat_turn(session_id, "user", user_text)
        store.add_chat_turn(session_id, "assistant", reply, provider=provider)
    except Exception:  # pragma: no cover - history must never fail a request
        logger.debug("Could not persist chat turns", exc_info=True)


@router.post("", response_model=ChatResponse, summary="Talk to the assistant")
async def chat(request: ChatRequest) -> ChatResponse:
    """Run one assistant turn with tool calling and confirmations."""
    raw_messages = [message.model_dump(exclude_none=True) for message in request.messages]
    try:
        run = await run_agent(
            raw_messages,
            session_id=request.session_id,
            project_path=request.project_path,
        )
    except LLMNotConfigured as exc:
        raise HTTPException(status_code=503, detail=redact_secrets(str(exc))) from exc
    except LLMError as exc:
        logger.warning("LLM request failed: %s", exc)
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc))) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc

    last_user = str(raw_messages[-1].get("content") or "") if raw_messages else ""
    _persist(run.session_id, last_user, run.reply, run.provider)
    return _to_response(run)


@router.post(
    "/confirmations/{confirmation_id}",
    response_model=ChatResponse,
    summary="Approve or reject a destructive action",
)
async def confirm(
    confirmation_id: str,
    request: ConfirmationRequest,
    session_id: str,
) -> ChatResponse:
    """Resume a paused turn after the user approves or rejects an action."""
    try:
        run = await resolve_confirmation(
            session_id,
            confirmation_id,
            approve=request.approve,
            repo_name=request.repo_name,
        )
    except AgentSessionError as exc:
        raise HTTPException(status_code=404, detail=redact_secrets(str(exc))) from exc
    except ConfirmationMismatch as exc:
        raise HTTPException(status_code=409, detail=redact_secrets(str(exc))) from exc
    except ConfirmationNotFound as exc:
        raise HTTPException(status_code=404, detail=redact_secrets(str(exc))) from exc
    except LLMNotConfigured as exc:
        raise HTTPException(status_code=503, detail=redact_secrets(str(exc))) from exc
    except LLMError as exc:
        logger.warning("LLM request failed while resuming: %s", exc)
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc))) from exc

    _persist(run.session_id, None, run.reply, run.provider)
    return _to_response(run)
