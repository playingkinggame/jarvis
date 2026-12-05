"""python -m desktop_pointer "how do I create a new tab in Chrome?"

Started by the JARVIS hub, or by hand.  Windows only for now (the click-through overlay
and the input polling use Win32).  Press Esc at any time to stop.
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading
from pathlib import Path

from . import core, winapi
from .status import StatusFile

DEFAULT_STATUS = "data/desktop-pointer.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="desktop_pointer", description="Ring the next control on your screen, step by step.")
    parser.add_argument("task", help='What you want to do, e.g. "how do I create a new tab in Chrome?"')
    parser.add_argument("--no-speak", action="store_true", help="do not read the steps aloud")
    parser.add_argument("--max-steps", type=int, default=core.MAX_STEPS)
    parser.add_argument("--status-file", default=DEFAULT_STATUS)
    parser.add_argument("--model", default="", help="Gemini model (default: your GEMINI_MODEL)")
    parser.add_argument("--allow-other-os", action="store_true", help="development only: run the loop without Windows input")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
    log = logging.getLogger("desktop_pointer")

    status = StatusFile(Path(args.status_file), args.task)
    if not winapi.IS_WINDOWS and not args.allow_other_os:
        status("error", message="The screen pointer works on Windows for now.")
        log.error("The screen pointer works on Windows for now.")
        return 2

    winapi.enable_dpi_awareness()           # before any window exists, or every ring is off by the display scale
    from backend.config import get_settings

    from .inputs import PollingInputs
    from .overlay import OverlayError, TkOverlay
    from .screen import ScreenGrabber
    from .vision import GeminiVision

    settings = get_settings()
    models = [args.model or settings.gemini_model, settings.gemini_fallback_model]
    try:
        vision = GeminiVision(settings.gemini_api_key, models, thinking_level=settings.gemini_thinking_level or None)
    except core.VisionError as exc:
        status("error", message=str(exc))
        log.error("%s", exc)
        return 3

    status("starting")
    width, height = winapi.screen_size()
    try:
        overlay = TkOverlay(width, height)
    except OverlayError as exc:
        status("error", message=str(exc))
        log.error("%s", exc)
        return 4
    speaker = winapi.SapiSpeaker(enabled=not args.no_speak)
    outcome: list[str] = []

    def work() -> None:
        try:
            outcome.append(core.run_guide(
                args.task, screen=ScreenGrabber(), vision=vision, overlay=overlay,
                inputs=PollingInputs(winapi.WinDevice()), speaker=speaker, status=status, max_steps=args.max_steps))
        except Exception as exc:  # noqa: BLE001 - never leave a ring on the screen
            log.exception("guide crashed")
            status("error", message=f"The guide stopped unexpectedly: {exc}")
            outcome.append("error")
        finally:
            speaker.stop()

    overlay.run(work)
    result = outcome[0] if outcome else "stopped"
    status("finished", message=result)
    log.info("finished: %s", result)
    return 0 if result in ("done", "stopped", "cannot", "timeout", "max_steps") else 1


if __name__ == "__main__":
    sys.exit(main())
