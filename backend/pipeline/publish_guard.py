"""One active publish per project path.

The FastAPI server runs a single process, so a small in-memory registry is
enough to make repeated approvals idempotent: the first caller owns the job and
later callers receive the active job id instead of starting a second push.
"""

from __future__ import annotations

import threading
from pathlib import Path

_lock = threading.Lock()
_active: dict[str, str] = {}


def project_key(path: str | Path) -> str:
    """Return a stable key for a project folder."""
    try:
        return str(Path(path).resolve()).casefold()
    except (OSError, RuntimeError):
        return str(path).casefold()


def claim(key: str, job_id: str) -> tuple[bool, str]:
    """Claim ``key`` for ``job_id``.

    Returns ``(True, job_id)`` for the first caller and ``(False, active_id)``
    for every later caller until :func:`release` runs.
    """
    with _lock:
        existing = _active.get(key)
        if existing:
            return False, existing
        _active[key] = job_id
        return True, job_id


def release(key: str, job_id: str) -> None:
    """Release ``key`` only when ``job_id`` still owns it."""
    with _lock:
        if _active.get(key) == job_id:
            _active.pop(key, None)


def active_job(key: str) -> str | None:
    """Return the job currently publishing this path, if any."""
    with _lock:
        return _active.get(key)
