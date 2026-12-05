"""Waiting for the person: a click on the ring, typing, Enter, or Esc.

Polls the mouse and keyboard (``GetAsyncKeyState``) instead of installing a hook, so it
needs no extra packages and cannot get stuck in anyone's input path.  The low-level
``device`` is injected, which is how the tests drive it.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

from .core import Rect, inside
from .winapi import MODIFIER_KEYS, VK_ESCAPE, VK_RETURN, VK_RIGHT


class Device(Protocol):
    def cursor(self) -> tuple[int, int]: ...
    def left_down(self) -> bool: ...
    def keys_down(self) -> set[int]: ...


class PollingInputs:
    def __init__(
        self,
        device: Device,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll: float = 0.01,
        idle_after_typing: float = 1.5,
    ) -> None:
        self._dev = device
        self._clock = clock
        self._sleep = sleep
        self._poll = poll
        self._idle = idle_after_typing

    def wait(self, rect: Rect, action: str, timeout: float) -> str:
        """Block until the step is done.  Returns ``hit`` | ``next`` | ``esc`` | ``timeout``.

        click  -> the person clicks inside the ring.
        type   -> they type (any key) and pause, or press Enter; a click in the field alone does not finish it.
        info   -> they click the ring, or press Enter / Right arrow.
        Esc always stops.  A press that is already held when the step starts is ignored.
        """
        deadline = self._clock() + timeout
        was_down = self._dev.left_down()
        previous = self._dev.keys_down()
        last_key_at: float | None = None
        while self._clock() < deadline:
            self._sleep(self._poll)
            down = self._dev.left_down()
            keys = self._dev.keys_down()
            fresh = keys - previous
            if VK_ESCAPE in fresh:
                return "esc"
            if down and not was_down:
                x, y = self._dev.cursor()
                if inside(rect, x, y) and action != "type":
                    return "hit"
            if action == "type":
                if VK_RETURN in fresh:
                    return "next"
                if fresh - MODIFIER_KEYS:
                    last_key_at = self._clock()
                if last_key_at is not None and self._clock() - last_key_at >= self._idle:
                    return "hit"
            elif action == "info" and (VK_RETURN in fresh or VK_RIGHT in fresh):
                return "next"
            was_down, previous = down, keys
        return "timeout"
