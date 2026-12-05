"""Desktop pointer, hub side: decide when a question is about ANOTHER program, and run the helper.

"How do I create a new tab in Chrome?" is not about JARVIS's own buttons (pointer mode rings
those inside the page), it is about something on the owner's real screen.  The hub then
asks permission, and on "Allow" starts ``python -m desktop_pointer`` as a separate process:
that process takes the screenshots, asks Gemini, and draws the ring over every program.

Nothing is captured until the owner allows it.  "Allow this time" covers one guide; "Always allow" is saved on
this computer (``data/desktop-pointer-consent.json``, not in git), so a spoken request made from any other window
starts straight away, with no card to click.  "Ask me each time" in the chat takes it back.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from backend.config import ROOT_DIR, get_settings
from desktop_pointer import status as dp_status

from . import pointer

logger = logging.getLogger(__name__)

STATUS_PATH = ROOT_DIR / "data" / "desktop-pointer.json"
CONSENT_PATH = ROOT_DIR / "data" / "desktop-pointer-consent.json"
LOG_PATH = ROOT_DIR / "logs" / "desktop-pointer.log"
_proc: subprocess.Popen | None = None

_APPS = (
    r"google chrome|chrome|microsoft edge|edge browser|edge|firefox|brave|opera|safari|excel|word|powerpoint|outlook|onenote|"
    r"teams|zoom|slack|discord|whatsapp|telegram|spotify|vs ?code|visual studio(?: code)?|notepad\+*|file explorer|"
    r"windows explorer|windows settings|windows|control panel|task manager|photoshop|illustrator|premiere(?: pro)?|"
    r"after effects|davinci(?: resolve)?|capcut|canva|figma|obs(?: studio)?|vlc|blender|unity|unreal|android studio|"
    r"pycharm|intellij|powershell|command prompt|youtube|gmail|google (?:docs|sheets|slides|drive|meet|maps|calendar|photos)|"
    r"linkedin|twitter|facebook|reddit|chatgpt|notion|trello|jira|wordpress|shopify|ms paint|paint|snipping tool|calculator"
)
#: "in Chrome", "using Premiere", "on Windows": a preposition makes it clear the app is the place, not just a word.
_APP_RE = re.compile(r"\b(?:in|on|inside|within|using|with|from|via|through)\s+(?:the\s+|my\s+|a\s+)?(?:microsoft\s+|google\s+|ms\s+)?(?:" + _APPS + r")\b", re.I)
_SCREEN_RE = re.compile(
    r"\b(?:on\s+(?:my|the|this)\s+screen|on\s+screen|in\s+this\s+(?:app|window|program|page|tab|software|website|site)|right\s+here|"
    r"point\s+(?:it\s+|that\s+|this\s+)?out|point\s+(?:at|to|me\s+to)|show\s+me\s+where|where\s+do\s+i\s+click|what\s+do\s+i\s+click|"
    r"which\s+button|ring\s+(?:it|the)|highlight\s+(?:it|the))\b",
    re.I,
)
_HOW_EXTRA = re.compile(r"\bshow\s+me\b|\bguide\s+me\b|\bwalk\s+me\b|\bwhere\s+do\s+i\s+click\b|\bwhat\s+do\s+i\s+click\b|\bwhich\s+button\b", re.I)
_LEAD = re.compile(r"^\s*(?:hey\s+|ok(?:ay)?\s+)?jarvis\s*[,:\-]?\s*", re.I)


def clean_task(text: str) -> str:
    return " ".join(_LEAD.sub("", str(text or "")).split())[:300]


def classify(text: str) -> str | None:
    """``app`` (names another program), ``screen`` (asks to be shown on screen), or None."""
    t = str(text or "")
    if not (pointer.asks_how(t) or _HOW_EXTRA.search(t)):
        return None
    if _APP_RE.search(t):
        return "app"
    if _SCREEN_RE.search(t):
        return "screen"
    return None


def availability() -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "Pointing at other programs works on Windows for now."
    try:
        import PIL  # noqa: F401
    except ImportError:
        return False, "Pointing at other programs needs Pillow: run pip install pillow."
    if not get_settings().gemini_api_key:
        return False, "Pointing at other programs needs GEMINI_API_KEY in your .env file."
    return True, ""


def ask_text() -> str:
    return ("I can point that out on your real screen. To do it I take a screenshot of your main display at each step and send it "
            "to Gemini to find the right button. Nothing is saved, and I never click for you. Press Esc any time to stop. Allow it?")


def started_text(voice: bool = False) -> str:
    """What JARVIS says when a saved "Always allow" lets it start without asking."""
    if voice:
        return "On it. Click each ring I draw on your screen. Press Escape to stop."
    return "On it. Click each ring I draw on your screen and I'll show the next one. Press Esc to stop."


def always_allowed() -> bool:
    """True when the owner chose "Always allow" (saved on this computer, so it also covers voice requests)."""
    try:
        data = json.loads(CONSENT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("always") is True


def set_always_allowed(value: bool) -> bool:
    """Save or withdraw "Always allow".  Returns the new state."""
    if not value:
        try:
            CONSENT_PATH.unlink(missing_ok=True)
        except OSError:
            logger.warning("could not remove %s", CONSENT_PATH)
        return always_allowed()
    try:
        CONSENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CONSENT_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps({"always": True, "granted": time.time()}), encoding="utf-8")
        os.replace(tmp, CONSENT_PATH)
    except OSError as exc:
        raise RuntimeError("Could not save your choice on this computer.") from exc
    return True


def _alive() -> bool:
    return _proc is not None and _proc.poll() is None


def status() -> dict:
    data = dp_status.read(STATUS_PATH) or {}
    running = _alive()
    state = str(data.get("state") or "idle")
    if not running and state in dp_status.ACTIVE:
        state = "stopped"             # the process died without saying goodbye
    return {"running": running, "state": state, "step": int(data.get("step") or 0), "say": data.get("say") or "",
            "message": data.get("message") or "", "task": data.get("task") or ""}


def start(task: str) -> dict:
    """Start a guide (replacing a running one).  Returns the status."""
    global _proc
    task = clean_task(task)
    if len(task) < 3:
        raise ValueError("Tell me what you want to do first.")
    ok, reason = availability()
    if not ok:
        raise RuntimeError(reason)
    stop()
    dp_status.StatusFile(STATUS_PATH, task).write("starting")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG_PATH, "ab")  # noqa: SIM115 - handed to the child process
    flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) if sys.platform == "win32" else 0
    try:
        _proc = subprocess.Popen(
            [sys.executable, "-m", "desktop_pointer", task, "--status-file", str(STATUS_PATH)],
            cwd=str(ROOT_DIR), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags,
        )
    except OSError as exc:
        logger.exception("could not start the desktop pointer")
        dp_status.StatusFile(STATUS_PATH, task).write("error", message="Could not start the screen pointer.")
        raise RuntimeError("Could not start the screen pointer.") from exc
    logger.info("Desktop pointer started (pid %s): %s", _proc.pid, task)
    return status()


def stop() -> None:
    """Stop the guide; its overlay disappears with the process."""
    global _proc
    proc, _proc = _proc, None
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    dp_status.StatusFile(STATUS_PATH).write("stopped")
