"""Periodic local maintenance tasks.

The scheduler only refreshes the repository index.  Summaries and profile
snapshots are generated on demand so background work never spends LLM credits
without the owner asking.
"""

from __future__ import annotations

import asyncio
import logging

from backend.config import get_settings
from backend.events import publish_event
from backend.memory.repo_index import refresh_repo_index_async

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_SECONDS = 6 * 60 * 60
INITIAL_DELAY_SECONDS = 10


class Scheduler:
    """Run periodic maintenance in a single managed task."""

    def __init__(self, *, interval_seconds: int = DEFAULT_INTERVAL_SECONDS) -> None:
        self.interval_seconds = max(60, int(interval_seconds))
        self._task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> "Scheduler":
        """Start the scheduler when background jobs are enabled."""
        if not get_settings().background_jobs or self.running:
            return self
        self._stopping.clear()
        self._task = asyncio.create_task(self._loop(), name="gitpilot-scheduler")
        logger.info("Scheduler started (repo index every %ds)", self.interval_seconds)
        return self

    async def _loop(self) -> None:
        try:
            await asyncio.sleep(INITIAL_DELAY_SECONDS)
            while not self._stopping.is_set():
                await self.refresh_once()
                try:
                    await asyncio.wait_for(self._stopping.wait(), timeout=self.interval_seconds)
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception:  # pragma: no cover - keep maintenance non-fatal
            logger.exception("Scheduler stopped after an unexpected error")

    async def refresh_once(self) -> None:
        """Refresh the repository index when GitHub is configured."""
        settings = get_settings()
        if not settings.github_configured:
            return
        try:
            count = await refresh_repo_index_async()
            publish_event(
                f"Repository index refreshed ({count} repositories)",
                type="index",
                level="success",
            )
        except Exception as exc:  # pragma: no cover - network and scope failures
            logger.warning("Scheduled repository index refresh failed: %s", exc)
            publish_event(
                f"Repository index refresh failed: {exc}",
                type="index",
                level="warning",
            )

    async def stop(self) -> None:
        """Stop the scheduler and wait for the task to exit."""
        self._stopping.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Scheduler task ended with an error", exc_info=True)
            self._task = None
        logger.info("Scheduler stopped")


_scheduler: Scheduler | None = None


def start_scheduler() -> Scheduler:
    """Return the process-wide scheduler (call ``start`` during lifespan)."""
    global _scheduler
    if _scheduler is None:
        _scheduler = Scheduler()
    return _scheduler


async def stop_scheduler() -> None:
    """Stop and forget the scheduler."""
    global _scheduler
    if _scheduler is not None:
        await _scheduler.stop()
        _scheduler = None
