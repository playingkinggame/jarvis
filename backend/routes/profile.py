"""Profile page API with a local snapshot cache."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

from backend.github_api.client import (
    GitHubAuthError,
    GitHubError,
    GitHubPermissionError,
    GitHubRateLimitError,
)
from backend.memory import profile_cache
from backend.schemas import ProfileOut
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/profile", tags=["profile"])


def _out(cached: dict) -> ProfileOut:
    return ProfileOut(
        username=str(cached.get("username") or ""),
        fetched_at=cached.get("fetched_at"),
        data=cached.get("data") or {},
    )


@router.get("", response_model=ProfileOut, summary="GitHub profile intelligence")
async def get_profile(
    username: str | None = Query(default=None, description="Defaults to the authenticated user"),
    include_checks: bool = Query(default=True, description="Include README and security checks"),
    refresh: bool = Query(default=False, description="Ignore the local cache and refetch"),
) -> ProfileOut:
    """Return a cached profile snapshot, refetching only when asked.

    A fresh snapshot costs many GitHub calls, so the cache is used by default.
    GitHub permission failures include the missing scope in the detail message.
    """
    if not refresh:
        cached = profile_cache.get_cached_profile(username)
        if cached is not None:
            return _out(cached)

    try:
        result = await profile_cache.refresh_profile(username, include_checks=include_checks)
    except GitHubAuthError as exc:
        raise HTTPException(status_code=401, detail=redact_secrets(str(exc))) from exc
    except GitHubRateLimitError as exc:
        raise HTTPException(status_code=429, detail=redact_secrets(str(exc))) from exc
    except GitHubPermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail=redact_secrets(str(exc)),
            headers={"X-Required-Scope": exc.scope or ""},
        ) from exc
    except GitHubError as exc:
        logger.warning("Profile fetch failed: %s", exc)
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc))) from exc

    return _out(result)


@router.delete("", summary="Clear the cached profile")
def clear_cache() -> dict[str, bool]:
    """Drop the cached snapshot so the next request refetches."""
    profile_cache.invalidate_profile()
    return {"cleared": True}
