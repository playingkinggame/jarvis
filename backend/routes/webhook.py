"""Inbound webhook receiver for GitHub deliveries.

GitPilot-AI binds to loopback, so this endpoint is meant for a local tunnel or
for the "Send test delivery" button.  When ``WEBHOOK_SECRET`` is set the
``X-Hub-Signature-256`` HMAC is verified before anything is published.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.config import get_settings
from backend.events import publish_event

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/webhook", tags=["webhook"])

MAX_PAYLOAD_BYTES = 1_000_000


def _verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    """Compare the GitHub HMAC signature in constant time."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    provided = header.split("=", 1)[1].strip()
    return hmac.compare_digest(expected, provided)


@router.post("/github", summary="Receive a GitHub webhook delivery")
async def github_webhook(request: Request) -> dict[str, Any]:
    """Accept a delivery, verify its signature and publish an activity event."""
    body = await request.body()
    if len(body) > MAX_PAYLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Payload too large")

    settings = get_settings()
    if settings.webhook_secret:
        signature = request.headers.get("x-hub-signature-256")
        if not _verify_signature(settings.webhook_secret, body, signature):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

    event = request.headers.get("x-github-event", "unknown")
    delivery = request.headers.get("x-github-delivery", "")
    try:
        payload = json.loads(body.decode("utf-8")) if body else {}
    except (ValueError, UnicodeDecodeError):
        payload = {}

    repository = payload.get("repository") if isinstance(payload, dict) else None
    full_name = repository.get("full_name") if isinstance(repository, dict) else None
    action = payload.get("action") if isinstance(payload, dict) else None
    message = f"GitHub webhook: {event}"
    if action:
        message += f" ({action})"
    if full_name:
        message += f" on {full_name}"

    publish_event(
        message,
        type="webhook",
        level="info",
        repo=str(full_name) if full_name else None,
    )
    logger.info("webhook event=%s delivery=%s repo=%s", event, delivery, full_name)
    return {"received": True, "event": event, "delivery": delivery, "repo": full_name}
