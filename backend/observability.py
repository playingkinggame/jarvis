"""One-line ``[API]`` visibility for every external call JARVIS makes.

The terminal shows what actually left the machine::

    [API] IMAGE      cloudflare-flux OK 3.1s
    [API] EXPORT     story 1080x1920 OK
    [API] INSTAGRAM  publish story OK  id=...
    [API] INSTAGRAM  dm @name BLOCKED code=DM_WINDOW_CLOSED

Lines never carry secrets, captions or tokens: only a kind, a short target, a
status and an optional code or duration.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger("jarvis.api")

#: Longest field value printed on an ``[API]`` line.
MAX_FIELD = 60


def _short(value: object) -> str:
    """Collapse whitespace and cap one field so a line stays a line."""
    text = " ".join(str(value).split())
    return text[:MAX_FIELD]


def log_api(kind: str, detail: str = "", *, status: str = "OK", seconds: float | None = None,
            code: str = "", **fields: object) -> None:
    """Write one ``[API] KIND detail STATUS`` line for an external call."""
    parts = [f"[API] {str(kind or 'call').upper():<10}", _short(detail)]
    if status:
        parts.append(status.upper())
    if seconds is not None:
        parts.append(f"{seconds:.1f}s")
    if code:
        parts.append(f"code={_short(code)}")
    for key, value in fields.items():
        if value in (None, ""):
            continue
        parts.append(f"{key}={_short(value)}")
    logger.info(" ".join(parts))


class Timer:
    """Measure one call: ``with Timer() as timer: ...`` then ``timer.seconds``."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.seconds = 0.0

    def __enter__(self) -> "Timer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.seconds = time.perf_counter() - self.started
