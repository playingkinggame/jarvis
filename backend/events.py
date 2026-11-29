"""In-process activity events and Server-Sent Events.

Events are intentionally ephemeral: the action log in SQLite is the durable
history.  Subscribers receive a bounded queue so a slow browser can never grow
memory without limit.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from datetime import datetime, timezone
from typing import AsyncIterator
from uuid import uuid4

from backend.schemas import ActivityEvent
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

_MAX_RECENT = 100
_MAX_QUEUE = 100

_subscribers: set[asyncio.Queue[ActivityEvent]] = set()
_recent: deque[ActivityEvent] = deque(maxlen=_MAX_RECENT)


def publish_event(
    message: str,
    *,
    type: str = "activity",
    level: str = "info",
    repo: str | None = None,
    job_id: str | None = None,
) -> ActivityEvent:
    """Publish one sanitized event to every connected SSE client.

    This function is safe to call from synchronous or asynchronous code on the
    server's event loop.  Queue overflows drop the oldest queued event rather
    than blocking the caller.
    """
    if level not in {"info", "success", "warning", "error"}:
        level = "info"
    event = ActivityEvent(
        id=uuid4().hex,
        type=(type or "activity")[:40],
        level=level,  # type: ignore[arg-type]
        message=redact_secrets(str(message or ""))[:2000],
        repo=repo,
        job_id=job_id,
        created_at=datetime.now(timezone.utc),
    )
    _recent.appendleft(event)
    for queue in list(_subscribers):
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
                queue.put_nowait(event)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass
        except Exception:  # pragma: no cover - a closed loop must not break callers
            logger.debug("Could not publish event to a subscriber", exc_info=True)
    logger.info("event type=%s level=%s repo=%s message=%s", type, level, repo or "-", event.message[:300])
    return event


def recent_events(limit: int = 50) -> list[dict]:
    """Return recent events newest first as JSON-friendly dictionaries."""
    return [event.model_dump(mode="json") for event in list(_recent)[: max(1, min(200, limit))]]


def subscriber_count() -> int:
    """Return the number of connected SSE clients (used by status/debug)."""
    return len(_subscribers)


async def event_stream() -> AsyncIterator[str]:
    """Yield SSE frames, including keepalives, until the client disconnects."""
    queue: asyncio.Queue[ActivityEvent] = asyncio.Queue(maxsize=_MAX_QUEUE)
    _subscribers.add(queue)
    try:
        yield "retry: 3000\n\n"
        for event in reversed(list(_recent)[:10]):
            yield f"data: {json.dumps(event.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15)
                yield f"data: {json.dumps(event.model_dump(mode='json'), ensure_ascii=False)}\n\n"
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
    except asyncio.CancelledError:
        raise
    finally:
        _subscribers.discard(queue)
