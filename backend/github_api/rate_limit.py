"""GitHub rate-limit parsing helpers.

GitHub reports limits in response headers.  The client records the latest
values so tools can explain a rate-limit failure instead of crashing, and can
honour ``Retry-After`` during retries.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Mapping


@dataclass(frozen=True)
class RateLimitInfo:
    """Snapshot of GitHub's rate-limit headers."""

    limit: int | None = None
    remaining: int | None = None
    used: int | None = None
    reset_at: datetime | None = None
    resource: str | None = None

    @property
    def exhausted(self) -> bool:
        """Return True when the primary limit is known to be used up."""
        return self.remaining == 0

    def seconds_until_reset(self, now: datetime | None = None) -> float | None:
        """Return seconds until the window resets, if the reset is known."""
        if self.reset_at is None:
            return None
        current = now or datetime.now(timezone.utc)
        return max(0.0, (self.reset_at - current).total_seconds())


def _header(headers: Mapping[str, str], name: str) -> str | None:
    """Case-insensitive header lookup that works with dicts and httpx.Headers."""
    value = headers.get(name)
    if value is not None:
        return value
    lowered = name.lower()
    for key, candidate in headers.items():
        if key.lower() == lowered:
            return candidate
    return None


def _int_header(headers: Mapping[str, str], name: str) -> int | None:
    raw = _header(headers, name)
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def parse_rate_limit(headers: Mapping[str, str], now: datetime | None = None) -> RateLimitInfo:
    """Parse GitHub rate-limit headers into a :class:`RateLimitInfo`."""
    reset_raw = _int_header(headers, "x-ratelimit-reset")
    reset_at = None
    if reset_raw is not None:
        try:
            reset_at = datetime.fromtimestamp(reset_raw, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            reset_at = None
    return RateLimitInfo(
        limit=_int_header(headers, "x-ratelimit-limit"),
        remaining=_int_header(headers, "x-ratelimit-remaining"),
        used=_int_header(headers, "x-ratelimit-used"),
        reset_at=reset_at,
        resource=_header(headers, "x-ratelimit-resource"),
    )


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Parse ``Retry-After`` (seconds or HTTP date) into a delay in seconds."""
    if not value:
        return None
    cleaned = value.strip()
    try:
        seconds = float(cleaned)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    return max(0.0, (retry_at - current).total_seconds())


def reset_description(info: RateLimitInfo, now: datetime | None = None) -> str:
    """Return a human-readable rate-limit reset description."""
    seconds = info.seconds_until_reset(now)
    if seconds is None:
        return "unknown reset time"
    current = now or datetime.now(timezone.utc)
    reset_at = current + timedelta(seconds=seconds)
    return f"resets at {reset_at.strftime('%Y-%m-%d %H:%M UTC')}"
