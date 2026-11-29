"""Managed background tasks used by the scheduler."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)


class BackgroundJobs:
    """Own a set of asyncio tasks and cancel them cleanly on shutdown."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    @property
    def running(self) -> int:
        """Number of tasks still executing."""
        return len(self._tasks)

    def submit(self, coroutine: Coroutine[Any, Any, Any], *, name: str = "gitpilot-job") -> asyncio.Task[Any] | None:
        """Schedule one coroutine, returning ``None`` after shutdown."""
        if self._closed:
            coroutine.close()
            return None
        task = asyncio.create_task(coroutine, name=name[:60])
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        try:
            error = task.exception()
        except Exception:  # pragma: no cover - defensive
            return
        if error:
            logger.error("Background job %s failed: %s", task.get_name(), error, exc_info=error)

    async def shutdown(self, timeout: float = 5.0) -> None:
        """Cancel pending tasks and wait briefly for them to finish."""
        self._closed = True
        tasks = [task for task in self._tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=timeout)
        self._tasks.clear()


_jobs: BackgroundJobs | None = None


def get_jobs() -> BackgroundJobs:
    """Return the process-wide task runner."""
    global _jobs
    if _jobs is None:
        _jobs = BackgroundJobs()
    return _jobs
