"""Start and stop the voice worker next to the JARVIS server."""

from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path

from backend.config import ROOT_DIR, get_settings, masked_secret

logger = logging.getLogger("jarvis.voice")
LOG_PATH = ROOT_DIR / "logs" / "voice-worker.log"
_proc: subprocess.Popen | None = None


def livekit_installed() -> bool:
    """True when the LiveKit packages are importable in this environment."""
    try:
        return importlib.util.find_spec("livekit.agents") is not None and importlib.util.find_spec("livekit.api") is not None
    except (ImportError, ValueError):
        return False


def configured() -> bool:
    s = get_settings()
    return bool(s.livekit_url and s.livekit_api_key and s.livekit_api_secret)


def worker_running() -> bool:
    return _proc is not None and _proc.poll() is None


def status() -> dict:
    """What the UI needs to decide whether the mic button can work."""
    installed = livekit_installed()
    keys = configured()
    if masked_secret("LIVEKIT_API_SECRET"):
        reason = (
            "LIVEKIT_API_SECRET in .env is only dots (the masked view from the LiveKit dashboard). "
            "LiveKit shows a secret once: create a new key in Settings > API keys, paste the real "
            "secret, then restart JARVIS."
        )
    elif not keys:
        reason = "Add LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET to .env, then restart JARVIS."
    elif not installed:
        reason = "Install the voice packages:  pip install -r requirements.txt"
    else:
        reason = ""
    return {
        "configured": keys and installed,
        "keys": keys,
        "installed": installed,
        "worker": worker_running(),
        "reason": reason,
    }


def start_worker() -> bool:
    """Start the worker if voice is set up and it is not already running."""
    global _proc
    if worker_running():
        return True
    state = status()
    if not state["configured"]:
        return False
    s = get_settings()
    env = dict(os.environ)
    env.update(
        LIVEKIT_URL=s.livekit_url,
        LIVEKIT_API_KEY=s.livekit_api_key,
        LIVEKIT_API_SECRET=s.livekit_api_secret,
        VOICE_STT=s.voice_stt,
        VOICE_TTS=s.voice_tts,
        VOICE_GREETING=s.voice_greeting,
        PYTHONUNBUFFERED="1",
    )
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG_PATH, "ab")  # noqa: SIM115 - handed to the child process
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0
    try:
        _proc = subprocess.Popen(
            [sys.executable, "-m", "voice.agent", "start"],
            cwd=str(ROOT_DIR),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
    except OSError:
        logger.exception("could not start the voice worker")
        return False
    logger.info("Voice worker started (pid %s); log: %s", _proc.pid, Path(LOG_PATH).name)
    return True


def stop_worker() -> None:
    """Stop the worker (called on shutdown)."""
    global _proc
    proc, _proc = _proc, None
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
