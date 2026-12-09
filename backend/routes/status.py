"""Status and health endpoints."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Request
from sqlalchemy import func, select

from backend.config import get_settings
from backend.db import SessionLocal, check_db
from backend.llm.router import router_state
from backend.models import ActionLog
from backend.schemas import HealthResponse, ProviderStatus, StatusResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["status"])


def _action_count() -> int:
    """Return the number of logged actions, or 0 if the DB is unavailable."""
    try:
        with SessionLocal() as session:
            return int(session.execute(select(func.count(ActionLog.id))).scalar_one())
    except Exception:  # pragma: no cover - status must never fail on a cold DB
        logger.debug("Could not count actions", exc_info=True)
        return 0


def _provider_list() -> list[ProviderStatus]:
    """Describe both providers and mark the one that answered last."""
    settings = get_settings()
    state = router_state()
    return [
        ProviderStatus(
            name="groq",
            model=settings.groq_model,
            configured=settings.provider_ready("groq"),
            active=state.active_provider == "groq",
        ),
        ProviderStatus(
            name="gemini",
            model=settings.gemini_model,
            configured=settings.provider_ready("gemini"),
            active=state.active_provider == "gemini",
        ),
        *(
            ProviderStatus(
                name=name,
                model=getattr(settings, f"{name}_model"),
                configured=True,
                active=state.active_provider == name,
            )
            for name in ("nvidia", "ollama")
            if settings.provider_ready(name)
        ),
    ]


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
def health() -> HealthResponse:
    """Return a tiny payload used by run scripts and uptime checks."""
    return HealthResponse()


@router.get("/status", response_model=StatusResponse, summary="Application status")
def status(request: Request) -> StatusResponse:
    """Return configuration, LLM provider and database status.

    Secret values are never included; only booleans, model names and the
    current provider are exposed.
    """
    settings = get_settings()
    state = router_state()
    started_at = getattr(request.app.state, "started_at", None)
    uptime = max(0.0, time.monotonic() - started_at) if started_at else 0.0

    return StatusResponse(
        app=settings.app_name,
        version=settings.version,
        uptime_seconds=round(uptime, 3),
        dry_run=settings.dry_run,
        auto_approve=settings.auto_approve,
        github_configured=settings.github_configured,
        github_username=settings.github_username or None,
        providers=_provider_list(),
        active_provider=state.active_provider,
        last_fallback_reason=state.last_fallback_reason,
        db_ok=check_db(),
        action_count=_action_count(),
        max_agent_tool_calls=settings.max_agent_tool_calls,
        max_upload_mb=settings.max_upload_mb,
    )
