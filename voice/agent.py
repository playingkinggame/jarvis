"""JARVIS voice worker (LiveKit Agents).

This process is only the *ears and mouth*:

    you speak -> speech-to-text -> text goes to the JARVIS chat in the browser tab
    JARVIS chat reply -> text comes back here -> text-to-speech -> you hear it

The brain stays the normal JARVIS chat (same tools, memory, history and Approve
buttons), so there is nothing to keep in sync and voice can never do more than
typing can.  The browser and this worker talk over LiveKit data messages:

    jarvis.heard  worker -> browser   {"text": "what you said"}
    jarvis.speak  browser -> worker   {"text": "reply to say", "filler": false}
    jarvis.stop   browser -> worker   {}                      (stop talking now)

Run by ``python main.py`` automatically; by hand:  python -m voice.agent start
First-time setup of the optional turn-taking model:  python -m voice.agent download-files
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from livekit import rtc  # noqa: E402
from livekit.agents import (  # noqa: E402
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobExecutorType,
    JobProcess,
    StopResponse,
    cli,
    room_io,
)

from livekit.plugins import silero  # noqa: E402  (plugins must be imported on the main thread)
from voice.agent_name import AGENT_NAME  # noqa: E402
from voice.speakable import speakable  # noqa: E402

logger = logging.getLogger("jarvis.voice")

TOPIC_HEARD = "jarvis.heard"
TOPIC_SPEAK = "jarvis.speak"
TOPIC_STOP = "jarvis.stop"


def _stt_model() -> str:
    return os.getenv("VOICE_STT", "").strip() or "deepgram/nova-3"


def _tts_model() -> str:
    return os.getenv("VOICE_TTS", "").strip() or "cartesia/sonic-3"


class JarvisVoice(Agent):
    """Listens; hands every finished utterance to the browser; never answers by itself."""

    def __init__(self, on_heard) -> None:
        super().__init__(instructions="You are the voice of JARVIS. The chat window produces every reply.")
        self._on_heard = on_heard

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:  # noqa: ANN001
        text = (getattr(new_message, "text_content", None) or "").strip()
        if text:
            try:
                await self._on_heard(text)
            except Exception:  # pragma: no cover - a lost packet must not kill the call
                logger.exception("could not hand the utterance to the browser")
        raise StopResponse()  # JARVIS chat answers; the model here stays out of it


def prewarm(proc: JobProcess) -> None:
    """Load the voice-activity model once, before the first call."""
    proc.userdata["vad"] = silero.VAD.load()


def _turn_handling():
    """Smarter end-of-turn detection when available; plain voice-activity otherwise."""
    try:
        from livekit.agents import TurnHandlingOptions, inference

        return TurnHandlingOptions(turn_detection=inference.TurnDetector())
    except Exception as exc:  # pragma: no cover - older/newer livekit-agents
        logger.warning("turn detector unavailable (%s); using voice-activity turn taking", exc)
        return None


def build_session(vad) -> AgentSession:  # noqa: ANN001
    """The audio pipeline: speech-to-text in, text-to-speech out, no language model."""
    kwargs = {"stt": _stt_model(), "tts": _tts_model(), "vad": vad}
    handling = _turn_handling()
    if handling is not None:
        try:
            return AgentSession(**kwargs, turn_handling=handling)
        except Exception as exc:  # pragma: no cover
            logger.warning("turn handling options rejected (%s); falling back", exc)
    return AgentSession(**kwargs)


server = AgentServer(
    job_executor_type=JobExecutorType.THREAD,  # one local user: no extra processes, fast start, Windows-safe
    initialize_process_timeout=60,
    port=0,  # the worker's own health-check port: any free one, never a clash
)
server.setup_fnc = prewarm


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    session = build_session(ctx.proc.userdata["vad"])

    async def publish(topic: str, payload: dict) -> None:
        await ctx.room.local_participant.publish_data(
            json.dumps(payload).encode("utf-8"), reliable=True, topic=topic
        )

    agent = JarvisVoice(on_heard=lambda text: publish(TOPIC_HEARD, {"text": text}))

    def on_data(packet: rtc.DataPacket) -> None:
        if packet.topic not in (TOPIC_SPEAK, TOPIC_STOP):
            return
        if packet.topic == TOPIC_STOP:
            session.interrupt()
            return
        try:
            message = json.loads(packet.data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        spoken = speakable(str(message.get("text") or ""))
        if spoken:
            asyncio.create_task(_say(session, spoken))

    ctx.room.on("data_received", on_data)

    await session.start(
        agent=agent,
        room=ctx.room,
        room_options=room_io.RoomOptions(close_on_disconnect=True, delete_room_on_close=True),
    )
    await ctx.connect()

    greeting = os.getenv("VOICE_GREETING", "JARVIS online.").strip()
    if greeting:
        await _say(session, greeting)


async def _say(session: AgentSession, text: str) -> None:
    try:
        await session.say(text, allow_interruptions=True, add_to_chat_ctx=False)
    except Exception:  # pragma: no cover - the call may have just ended
        logger.exception("could not speak")


if __name__ == "__main__":
    cli.run_app(server)
