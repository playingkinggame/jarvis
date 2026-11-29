"""Action history and Server-Sent Event activity routes."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.events import event_stream, publish_event, recent_events, subscriber_count
from backend.memory import action_log

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["activity"])


@router.get("/actions", summary="List recorded actions")
def list_actions(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    tool_name: str | None = Query(default=None),
    repo: str | None = Query(default=None),
    risk: str | None = Query(default=None),
    success: bool | None = Query(default=None),
    query: str | None = Query(default=None),
    since: datetime | None = Query(default=None),
) -> dict[str, Any]:
    """Return a filtered page of the durable action log."""
    if risk and risk not in {"read", "write", "destructive"}:
        raise HTTPException(status_code=400, detail="risk must be read, write or destructive")
    items, total = action_log.list_actions(
        limit=limit,
        offset=offset,
        tool_name=tool_name,
        repo=repo,
        risk=risk,
        success=success,
        query=query,
        since=since,
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/actions/stats", summary="Action statistics")
def action_stats(days: int = Query(default=30, ge=1, le=365)) -> dict[str, Any]:
    """Return aggregate counts for the Activity and Memory pages."""
    return action_log.action_stats(days=days)


@router.get("/actions/{action_id}", summary="Read one action")
def get_action(action_id: int) -> dict[str, Any]:
    """Return one logged action with its redacted inputs."""
    item = action_log.get_action(action_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Action not found")
    return item


@router.delete("/actions", summary="Purge old actions")
def purge_actions(
    days: int = Query(default=180, ge=7, le=3650),
    confirm: bool = Query(default=False),
) -> dict[str, Any]:
    """Delete actions older than the retention window (requires ``confirm``)."""
    if not confirm:
        raise HTTPException(status_code=400, detail="Pass confirm=true to purge action history.")
    removed = action_log.purge_old_actions(days)
    publish_event(f"Purged {removed} actions older than {days} days", type="memory", level="warning")
    return {"removed": removed, "days": days}


@router.get("/events", summary="Activity stream (Server-Sent Events)")
async def events() -> StreamingResponse:
    """Stream sanitized activity events until the client disconnects."""
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/events/recent", summary="Recent activity events")
def events_recent(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    """Return buffered events so a reloaded page shows recent activity."""
    return {"items": recent_events(limit), "subscribers": subscriber_count()}
