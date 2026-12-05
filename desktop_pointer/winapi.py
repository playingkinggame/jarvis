"""The few Windows calls the pointer needs.  Nothing here runs at import time on other systems."""
from __future__ import annotations

import os
import subprocess
import sys

IS_WINDOWS = sys.platform == "win32"

VK_LBUTTON, VK_RBUTTON = 0x01, 0x02
VK_ESCAPE, VK_RETURN, VK_RIGHT = 0x1B, 0x0D, 0x27
#: Shift, Ctrl, Alt, Caps, Win, and the left/right variants: holding one is not "typing".
MODIFIER_KEYS = frozenset({0x10, 0x11, 0x12, 0x14, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5})

_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT, _WS_EX_LAYERED, _WS_EX_TOOLWINDOW, _WS_EX_NOACTIVATE = 0x20, 0x80000, 0x80, 0x08000000
_LWA_COLORKEY = 0x1
_GA_ROOT = 2
_WDA_EXCLUDEFROMCAPTURE = 0x11     # Windows 10 2004+: the window never shows up in screenshots
_CREATE_NO_WINDOW = 0x08000000
_OVERLAY_STYLE = _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE


def enable_dpi_awareness() -> None:
    """Make Windows hand us real pixels: without this a 150% display shifts every ring."""
    if not IS_WINDOWS:
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)      # per-monitor
    except Exception:  # noqa: BLE001 - older Windows
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass


def screen_size() -> tuple[int, int]:
    """Width and height of the primary display in pixels."""
    if IS_WINDOWS:
        import ctypes

        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    return 1920, 1080


def _user32():
    """A private user32 with proper argument types (handles must not be squeezed into a C int)."""
    import ctypes
    from ctypes import wintypes

    u = ctypes.WinDLL("user32", use_last_error=True)
    u.GetAncestor.argtypes, u.GetAncestor.restype = [wintypes.HWND, wintypes.UINT], wintypes.HWND
    u.GetWindowLongW.argtypes, u.GetWindowLongW.restype = [wintypes.HWND, ctypes.c_int], ctypes.c_long
    u.SetWindowLongW.argtypes, u.SetWindowLongW.restype = [wintypes.HWND, ctypes.c_int, ctypes.c_long], ctypes.c_long
    u.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD]
    u.SetLayeredWindowAttributes.restype = wintypes.BOOL
    u.GetLayeredWindowAttributes.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.COLORREF),
                                             ctypes.POINTER(wintypes.BYTE), ctypes.POINTER(wintypes.DWORD)]
    u.GetLayeredWindowAttributes.restype = wintypes.BOOL
    u.SetWindowDisplayAffinity.argtypes, u.SetWindowDisplayAffinity.restype = [wintypes.HWND, wintypes.DWORD], wintypes.BOOL
    return u


def _colorref(rgb: tuple[int, int, int]) -> int:
    r, g, b = rgb
    return r | (g << 8) | (b << 16)


def make_overlay(hwnd: int, key_rgb: tuple[int, int, int]) -> bool:
    """Turn Tk's window into a see-through, click-through overlay.  Returns True when Windows confirms it.

    Tk's ``winfo_id()`` is the *inner* client window; the visible top-level window is its root.  The styles
    belong on the top-level window ONLY: putting WS_EX_LAYERED on the inner window as well leaves it painting
    nothing, which showed up as a solid black screen.  The colour key is set here explicitly (not left to Tk),
    and the overlay is excluded from screenshots so the guide never photographs its own ring.
    Safe to call again and again: it re-applies whatever Tk may have reset.
    """
    if not IS_WINDOWS or not hwnd:
        return True
    import ctypes
    from ctypes import wintypes

    u = _user32()
    top = u.GetAncestor(hwnd, _GA_ROOT) or hwnd
    style = u.GetWindowLongW(top, _GWL_EXSTYLE)
    if style & _OVERLAY_STYLE != _OVERLAY_STYLE:
        u.SetWindowLongW(top, _GWL_EXSTYLE, style | _OVERLAY_STYLE)
    key = _colorref(key_rgb)
    u.SetLayeredWindowAttributes(top, key, 0, _LWA_COLORKEY)
    u.SetWindowDisplayAffinity(top, _WDA_EXCLUDEFROMCAPTURE)       # best effort: older Windows just says no
    got_key, alpha, flags = wintypes.COLORREF(), wintypes.BYTE(), wintypes.DWORD()
    ok = u.GetLayeredWindowAttributes(top, ctypes.byref(got_key), ctypes.byref(alpha), ctypes.byref(flags))
    final = u.GetWindowLongW(top, _GWL_EXSTYLE)
    return bool(ok) and bool(flags.value & _LWA_COLORKEY) and got_key.value == key and final & _OVERLAY_STYLE == _OVERLAY_STYLE


make_click_through = make_overlay    # the old name, kept so nothing else breaks


class WinDevice:
    """Mouse and keyboard state by polling (no hooks, no extra packages)."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._user32 = ctypes.windll.user32
        self._point = wintypes.POINT
        self._ctypes = ctypes
        swapped = bool(self._user32.GetSystemMetrics(23))   # SM_SWAPBUTTON
        self._primary = VK_RBUTTON if swapped else VK_LBUTTON
        self._scan = [vk for vk in range(0x08, 0xFF) if vk not in (0x01, 0x02, 0x04, 0x05, 0x06)]

    def cursor(self) -> tuple[int, int]:
        pt = self._point()
        self._user32.GetCursorPos(self._ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def left_down(self) -> bool:
        return bool(self._user32.GetAsyncKeyState(self._primary) & 0x8000)

    def keys_down(self) -> set[int]:
        state = self._user32.GetAsyncKeyState
        return {vk for vk in self._scan if state(vk) & 0x8000}


class SapiSpeaker:
    """Speaks with the built-in Windows voice (no packages).  A new sentence cuts off the old one."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and IS_WINDOWS
        self._proc: subprocess.Popen | None = None

    def say(self, text: str) -> None:
        if not self.enabled or not text.strip():
            return
        self.stop()
        env = dict(os.environ, JARVIS_SAY=text[:400])        # via the environment: no quoting, no injection
        script = ("Add-Type -AssemblyName System.Speech; "
                  "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak($env:JARVIS_SAY)")
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", script],
                env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW if IS_WINDOWS else 0,
            )
        except OSError:
            self.enabled = False

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass


class NullSpeaker:
    def say(self, text: str) -> None:  # noqa: D401
        return None

    def stop(self) -> None:
        return None
