"""Memory, recall, chat history and summary routes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.events import publish_event
from backend.memory import action_log, recall, repo_index, store, summarizer
from backend.schemas import MemoryItemIn, MemoryItemOut

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/memory", tags=["memory"])


@router.get("", response_model=list[MemoryItemOut], summary="List memory entries")
def list_memories(limit: int = Query(default=100, ge=1, le=500)) -> list[MemoryItemOut]:
    """Return stored owner preferences and assistant memory."""
    return [MemoryItemOut(**item) for item in store.list_memories(limit=limit)]


@router.put("", response_model=MemoryItemOut, summary="Create or update a memory")
def upsert_memory(payload: MemoryItemIn) -> MemoryItemOut:
    """Store one key/value memory. Credentials are rejected, not stored."""
    try:
        item = store.upsert_memory(payload.key, payload.value)
    except store.MemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    publish_event(f"Memory saved: {payload.key}", type="memory", level="info")
    return MemoryItemOut(**item)


@router.delete("/{key}", summary="Delete a memory")
def delete_memory(key: str) -> dict[str, Any]:
    """Remove one memory entry."""
    try:
        removed = store.delete_memory(key)
    except store.MemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": key}


@router.get("/search", summary="Search memory, actions and repositories")
def search_memory(
    q: str = Query(default="", max_length=256),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Search every local source the assistant uses for recall."""
    return recall.search(q, limit=limit)


@router.get("/context", summary="Prompt context preview")
def memory_context(q: str = Query(default="", max_length=256)) -> dict[str, Any]:
    """Return the compact context block the assistant would receive."""
    return {"query": q, "context": recall.build_context(q)}


@router.get("/stats", summary="Memory statistics")
def memory_stats() -> dict[str, Any]:
    """Return index, action and memory counters for the Memory page."""
    memories = store.list_memories(limit=500)
    return {
        "memories": len(memories),
        "index": repo_index.index_stats(),
        "actions": action_log.action_stats(days=30),
        "summaries": len(summarizer.list_summaries(limit=100)),
    }


@router.get("/chat/{session_id}", summary="Chat history for a session")
def chat_history(session_id: str, limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    """Return persisted chat turns so the UI can restore a conversation."""
    return {"session_id": session_id, "items": store.list_chat_turns(session_id, limit=limit)}


@router.delete("/chat/{session_id}", summary="Clear chat history")
def clear_chat(session_id: str, confirm: bool = Query(default=False)) -> dict[str, Any]:
    """Delete persisted turns for one session (requires ``confirm``)."""
    if not confirm:
        raise HTTPException(status_code=400, detail="Pass confirm=true to clear chat history.")
    removed = store.clear_chat(session_id)
    return {"session_id": session_id, "removed": removed}


@router.get("/summaries", summary="List stored summaries")
def list_summaries(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
    """Return daily and weekly summaries, newest first."""
    return {"items": summarizer.list_summaries(limit=limit)}


@router.post("/summaries", summary="Generate a daily or weekly summary")
async def create_summary(
    period: str = Query(default="daily", pattern="^(daily|weekly)$"),
    period_key: str | None = Query(default=None),
    force: bool = Query(default=False),
) -> dict[str, Any]:
    """Generate (or reuse) a summary of recorded actions."""
    try:
        summary = await summarizer.generate_summary(period, period_key, force=force)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    publish_event(f"{period.title()} summary ready for {summary['period_key']}", type="memory")
    return summary


@router.get("/summaries/{period}/{period_key}", summary="Read one summary")
def get_summary(period: str, period_key: str) -> dict[str, Any]:
    """Return a previously generated summary."""
    if period not in {"daily", "weekly"}:
        raise HTTPException(status_code=400, detail="period must be daily or weekly")
    item = summarizer.get_summary(period, period_key)
    if item is None:
        raise HTTPException(status_code=404, detail="Summary not found")
    return item
