"""Voice endpoints: status for the mic button and a short-lived LiveKit join token."""

from __future__ import annotations

import logging
from datetime import timedelta
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from backend.config import get_settings
from voice import launcher
from voice.agent_name import AGENT_NAME

logger = logging.getLogger("jarvis.voice")
router = APIRouter(prefix="/api/voice", tags=["voice"])
IDENTITY = "owner"


def _ws_url(url: str) -> str:
    """LiveKit's browser client wants a ws(s):// address."""
    url = url.strip().rstrip("/")
    if url.startswith("https://"):
        return "wss://" + url[len("https://"):]
    if url.startswith("http://"):
        return "ws://" + url[len("http://"):]
    return url


def mint_token(room: str) -> str:
    """A one-hour join token for this room that also asks LiveKit to send the voice worker in.

    The API secret stays on this machine; the browser only ever sees the signed token.
    """
    from livekit import api

    s = get_settings()
    token = (
        api.AccessToken(s.livekit_api_key, s.livekit_api_secret)
        .with_identity(IDENTITY)
        .with_name(s.owner_label or "Owner")
        .with_grants(api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True, can_publish_data=True))
        .with_room_config(api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)]))
        .with_ttl(timedelta(hours=1))
    )
    return token.to_jwt()


@router.get("/status")
async def voice_status() -> dict:
    return launcher.status()


@router.post("/token")
async def voice_token() -> dict:
    state = launcher.status()
    if not state["configured"]:
        raise HTTPException(503, state["reason"])
    if not launcher.worker_running() and not launcher.start_worker():
        raise HTTPException(503, "The voice worker could not start. See logs/voice-worker.log.")
    room = f"jarvis-{uuid4().hex[:10]}"
    try:
        token = mint_token(room)
    except Exception as exc:  # pragma: no cover - bad key material
        logger.exception("could not create a LiveKit token")
        raise HTTPException(500, "Could not create the LiveKit token. Check LIVEKIT_API_KEY / LIVEKIT_API_SECRET.") from exc
    return {"url": _ws_url(get_settings().livekit_url), "token": token, "room": room, "identity": IDENTITY}
