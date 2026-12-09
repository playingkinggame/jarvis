"""Settings, provider status and GitHub token routes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.config import get_settings
from backend.github_api.apps_oauth import app_summary
from backend.github_api.client import GitHubError, get_client
from backend.llm import LLMError, ProviderError
from backend.llm import gemini_client
from backend.llm.router import router_state
from backend.memory import store
from backend.routes.repos import github_http_error
from backend.schemas import ProviderStatus, SettingsOut, SettingsUpdate
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/settings", tags=["settings"])


def _providers() -> list[ProviderStatus]:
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


def _current() -> SettingsOut:
    settings = get_settings()
    state = router_state()
    return SettingsOut(
        dry_run=settings.dry_run,
        auto_approve=settings.auto_approve,
        max_agent_tool_calls=settings.max_agent_tool_calls,
        max_upload_mb=settings.max_upload_mb,
        owner_name=settings.owner_name,
        owner_bio=settings.owner_bio,
        github_username=settings.github_username,
        providers=_providers(),
        active_provider=state.active_provider,
    )


@router.get("", response_model=SettingsOut, summary="Read runtime settings")
def read_settings() -> SettingsOut:
    """Return runtime toggles and provider availability (never secret values)."""
    return _current()


@router.patch("", response_model=SettingsOut, summary="Update runtime settings")
def update_settings(payload: SettingsUpdate) -> SettingsOut:
    """Apply runtime toggles for this process.

    ``DRY_RUN`` and ``AUTO_APPROVE`` normally live in ``.env``; changing them here
    affects only the running process, so a restart restores the file values.
    """
    settings = get_settings()
    if payload.dry_run is not None:
        settings.dry_run = bool(payload.dry_run)
    if payload.auto_approve is not None:
        settings.auto_approve = bool(payload.auto_approve)
    if payload.owner_name is not None:
        cleaned = payload.owner_name.strip()
        settings.owner_name = cleaned
        if cleaned:
            try:
                store.upsert_memory("owner.name", cleaned)
            except store.MemoryError:
                logger.debug("Could not persist owner name", exc_info=True)
    if payload.owner_bio is not None:
        cleaned = payload.owner_bio.strip()
        settings.owner_bio = cleaned
        if cleaned:
            try:
                store.upsert_memory("owner.bio", cleaned)
            except store.MemoryError:
                logger.debug("Could not persist owner bio", exc_info=True)
    logger.info(
        "Runtime settings updated (dry_run=%s auto_approve=%s)",
        settings.dry_run,
        settings.auto_approve,
    )
    return _current()


@router.post("/providers/gemini/test", summary="Send one tiny Gemini request")
async def test_gemini() -> dict[str, Any]:
    """Verify the Gemini key/model with a minimal request.

    On a model-not-found response the error payload lists model names the key
    can actually use, so the owner does not have to guess.
    """
    settings = get_settings()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set")

    try:
        result = await gemini_client.chat(
            [{"role": "user", "content": "Reply with OK."}],
            model=settings.gemini_model,
            api_key=settings.gemini_api_key,
            timeout=20.0,
        )
    except ProviderError as exc:
        message = redact_secrets(str(exc))
        lowered = message.lower()
        model_missing = exc.status_code == 404 or (
            "model" in lowered
            and any(term in lowered for term in ("not found", "not supported", "does not exist", "not available"))
        )
        if model_missing:
            models: list[str] = []
            try:
                models = await gemini_client.list_models(
                    api_key=settings.gemini_api_key,
                    timeout=20.0,
                )
            except LLMError:
                logger.warning("Could not list Gemini models", exc_info=True)
            raise HTTPException(
                status_code=400,
                detail={
                    "message": message,
                    "available_models": models,
                },
            ) from exc
        raise HTTPException(status_code=502, detail=message) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc))) from exc

    return {
        "ok": True,
        "provider": result.provider,
        "model": result.model,
        "reply": result.content[:200],
    }


@router.post("/github/check", summary="Check the GitHub token")
async def check_github() -> dict[str, Any]:
    """Validate the token and report scopes and rate limit."""
    try:
        return await get_client().check_token()
    except Exception as exc:
        raise github_http_error(exc) from exc


@router.get("/apps", summary="GitHub App and OAuth summary")
async def apps() -> dict[str, Any]:
    """Return installations and OAuth grants the token can see."""
    try:
        return await app_summary()
    except GitHubError as exc:
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc))) from exc
