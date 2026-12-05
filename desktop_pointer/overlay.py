"""The ring and the caption, drawn on a transparent, click-through, always-on-top window.

Tk is not thread-safe, so the window lives on the main thread and the guide (which runs
on a worker thread) talks to it through a queue: ``show`` / ``message`` / ``hide`` /
``close`` just enqueue a command.  On Windows the window gets a colour key (everything
in ``KEY`` is see-through) plus the click-through style, so a click goes to whatever
program is underneath the ring, never to the ring.
"""
from __future__ import annotations

import logging
import math
import queue
import threading
from collections.abc import Callable

from .core import Rect, place_caption
from .winapi import IS_WINDOWS, make_overlay

logger = logging.getLogger(__name__)

KEY = "#010203"                 # drawn as nothing at all (Windows colour key)
KEY_RGB = (1, 2, 3)
PARKED = "1x1+-32000+-32000"    # where the window waits while a screenshot is taken
RING_COLORS = ("#962FBF", "#D62976", "#FA7E1E")     # the same purple, pink, orange as the JARVIS logo
CARD_BG, CARD_LINE, CARD_TEXT, CARD_MUTED = "#1B1730", "#962FBF", "#FFFFFF", "#9B93B8"
CARD_W = 360
TICK_MS = 40


def rounded_points(x1: float, y1: float, x2: float, y2: float, r: float) -> list[float]:
    """Polygon points for a rounded rectangle (draw with smooth=True)."""
    r = max(0.0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    return [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2,
            x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]


class OverlayError(RuntimeError):
    """The see-through window could not be set up.  Better to stop than to cover the screen in black."""


class TkOverlay:
    """Create on the main thread, call ``run`` there; use the other methods from any thread."""

    def __init__(self, width: int, height: int, *, windows: bool | None = None) -> None:
        import tkinter as tk
        from tkinter import font as tkfont

        self._tk = tk
        self.width, self.height = width, height
        self._windows = IS_WINDOWS if windows is None else windows
        self._q: queue.Queue = queue.Queue()
        self._phase = 0.0
        self._ring: list[int] = []
        self._ring_rect: Rect | None = None
        self._card_items: list[int] = []
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.geometry(f"{width}x{height}+0+0")
        self.root.configure(bg=KEY)
        self.root.attributes("-topmost", True)
        self.canvas = tk.Canvas(self.root, width=width, height=height, bg=KEY, highlightthickness=0, bd=0)
        self.canvas.pack()
        families = set(tkfont.families(self.root))
        face = "Segoe UI" if "Segoe UI" in families else "TkDefaultFont"
        self._font = (face, 13)
        self._small = (face, 9, "bold")
        if self._windows:
            self.root.attributes("-transparentcolor", KEY)
        self.root.deiconify()
        self.root.update_idletasks()
        self.root.update()
        self._hwnd = self.root.winfo_id() if self._windows else 0
        self._warned = False
        if self._windows and not make_overlay(self._hwnd, KEY_RGB):
            # Tk sometimes needs one more moment after the first paint; try once more before giving up.
            self.root.update()
            if not make_overlay(self._hwnd, KEY_RGB):
                self.root.destroy()
                raise OverlayError("Windows would not make the pointer window see-through, so I stopped before covering your screen.")

    # ---- thread-safe commands -------------------------------------------------
    def show(self, rect: Rect, say: str, label: str = "") -> None:
        self._q.put(("show", rect, say, label))

    def message(self, text: str) -> None:
        self._q.put(("message", text))

    def hide(self) -> None:
        self._q.put(("hide",))

    def close(self) -> None:
        self._q.put(("close",))

    def suspend(self, timeout: float = 2.0) -> None:
        """Clear everything and park the window off-screen; returns once that has happened (or after ``timeout``)."""
        done = threading.Event()
        self._q.put(("suspend", done))
        done.wait(timeout)

    def resume(self) -> None:
        self._q.put(("resume",))

    # ---- main thread ----------------------------------------------------------
    def run(self, worker: Callable[[], None]) -> None:
        """Start ``worker`` on a thread, then serve the window until ``close`` is called."""
        self.root.after(30, self._pump)
        self.root.after(TICK_MS, self._tick)
        self.root.after(1500, self._keep_on_top)
        threading.Thread(target=self._guarded(worker), name="guide", daemon=True).start()
        self.root.mainloop()

    def _guarded(self, worker: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                worker()
            finally:
                self.close()
        return run

    def _pump(self) -> None:
        try:
            while True:
                cmd = self._q.get_nowait()
                if cmd[0] == "show":
                    self._clear()
                    self._draw_ring(cmd[1])
                    self._draw_card(cmd[2], cmd[3], cmd[1])
                elif cmd[0] == "message":
                    self._clear()
                    self._draw_card(cmd[1], "", None)
                elif cmd[0] == "hide":
                    self._clear()
                elif cmd[0] == "suspend":
                    self._clear()
                    self.root.geometry(PARKED)
                    self.root.update_idletasks()
                    cmd[1].set()
                elif cmd[0] == "resume":
                    self.root.geometry(f"{self.width}x{self.height}+0+0")
                elif cmd[0] == "close":
                    self.root.destroy()
                    return
        except queue.Empty:
            pass
        self.root.after(30, self._pump)

    def _keep_on_top(self) -> None:
        try:
            self.root.attributes("-topmost", True)
            self.root.lift()
            if self._windows and not make_overlay(self._hwnd, KEY_RGB) and not self._warned:
                self._warned = True       # Tk reset something and Windows will not take it back: say so once
                logger.warning("overlay: Windows reports the window is no longer see-through")
            self.root.after(1500, self._keep_on_top)
        except self._tk.TclError:
            pass

    def _clear(self) -> None:
        self.canvas.delete("all")
        self._ring, self._card_items, self._ring_rect = [], [], None

    def _draw_ring(self, rect: Rect) -> None:
        self._ring_rect = rect
        self._ring = [
            self.canvas.create_polygon(rounded_points(*rect, 12), smooth=True, fill="", outline=color, width=w)
            for color, w in zip(RING_COLORS, (3, 3, 2))
        ]
        self._tick(reschedule=False)

    def _tick(self, reschedule: bool = True) -> None:
        if self._ring and self._ring_rect:
            self._phase += 0.22
            x1, y1, x2, y2 = self._ring_rect
            for i, item in enumerate(self._ring):
                grow = 2 + i * 4 + 2.5 * math.sin(self._phase - i * 0.6)
                self.canvas.coords(item, *rounded_points(x1 - grow, y1 - grow, x2 + grow, y2 + grow, 12 + grow))
        if reschedule:
            try:
                self.root.after(TICK_MS, self._tick)
            except self._tk.TclError:
                pass

    def _draw_card(self, text: str, label: str, rect: Rect | None) -> None:
        c = self.canvas
        items = []
        if label:
            items.append(c.create_text(0, 0, text=label.upper(), anchor="nw", fill=CARD_MUTED, font=self._small))
        body = c.create_text(0, 0, text=text, anchor="nw", fill=CARD_TEXT, font=self._font, width=CARD_W - 32)
        items.append(body)
        boxes = [c.bbox(item) for item in items]
        text_w = max(b[2] - b[0] for b in boxes)
        card_w = max(CARD_W if len(text) > 34 else text_w + 32, 160)
        card_h = sum(b[3] - b[1] for b in boxes) + 4 * (len(boxes) - 1) + 24   # stacked: label, gap, body
        if rect is None:
            left, top = (self.width - card_w) // 2, 64
        else:
            left, top = place_caption(rect, int(card_w), int(card_h), self.width, self.height)
        # Lay the texts out inside the card, then put the rounded background behind them.
        y = top + 12
        for item in items:
            bx1, by1, bx2, by2 = c.bbox(item)
            c.move(item, left + 16 - bx1, y - by1)
            y += (by2 - by1) + 4
        bg = c.create_polygon(rounded_points(left, top, left + card_w, top + card_h, 16), smooth=True,
                              fill=CARD_BG, outline=CARD_LINE, width=2)
        c.tag_lower(bg)
        self._card_items = [bg, *items]
