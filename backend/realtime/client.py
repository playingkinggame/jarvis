"""Shared async HTTP helpers for the realtime tools."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from backend.security import redact_secrets

logger = logging.getLogger(__name__)

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
DEFAULT_TIMEOUT = 15.0
DEFAULT_RETRIES = 1


class RealtimeError(RuntimeError):
    """A live-data request failed in a way the tool reports to the model."""


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    return {"User-Agent": USER_AGENT, "Accept": "application/json, text/plain, */*", **(extra or {})}


async def request_json(method: str, url: str, *, params: dict[str, Any] | None = None,
                       headers: dict[str, str] | None = None, json_body: dict[str, Any] | None = None,
                       timeout: float = DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES,
                       transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    """Perform one JSON request with a timeout, one retry and redacted errors."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, transport=transport) as client:
                response = await client.request(method, url, params=params, headers=_headers(headers), json=json_body)
            if response.status_code >= 500 and attempt < retries:
                last = RealtimeError(f"HTTP {response.status_code}")
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
            if response.status_code >= 400:
                raise RealtimeError(f"HTTP {response.status_code}: {redact_secrets(response.text)[:200]}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise RealtimeError("The provider returned a non-JSON response") from exc
            if not isinstance(payload, dict):
                raise RealtimeError("The provider returned an unexpected response shape")
            return payload
        except httpx.HTTPError as exc:
            last = exc
            if attempt < retries:
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
        except RealtimeError:
            raise
    raise RealtimeError(f"Could not reach the provider: {redact_secrets(str(last or 'network error'))}")


def now_iso() -> str:
    """UTC timestamp for data freshness notes."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
