"""Native Windows cursor text injector using Win32 SendInput (KEYEVENTF_UNICODE).

Types directly into whichever application currently has keyboard focus
(Epic, Cerner, Athena, Microsoft Word, Chrome, Notepad, etc.) without
requiring accessibility hooks or external keyboard libraries.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from ctypes import wintypes

logger = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_UNICODE = 0x0004
    VK_RETURN = 0x0D
    VK_CONTROL = 0x11
    VK_V = 0x56

    ULONG_PTR = wintypes.WPARAM

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("u", _INPUT_UNION),
        ]

    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT


class WindowsCursorTyper:
    """Injects transcribed clinical text at the active Windows cursor position."""

    def __init__(self, mode: str = "sendinput") -> None:
        self.mode = mode

    def type_text(self, text: str, append_space: bool = True) -> None:
        if not text:
            return
        payload = f"{text} " if (append_space and not text.endswith(("\n", " "))) else text

        if not IS_WINDOWS:
            logger.warning("WindowsCursorTyper called on non-Windows OS; skipping: %r", payload)
            return

        if self.mode == "clipboard":
            self._paste_via_clipboard(payload)
        else:
            self._send_unicode_text(payload)

    def _send_unicode_text(self, text: str) -> None:
        events: list[INPUT] = []
        for ch in text:
            if ch == "\n":
                events.append(self._vk_event(VK_RETURN, key_up=False))
                events.append(self._vk_event(VK_RETURN, key_up=True))
                continue

            # Handle UTF-16 surrogate pairs cleanly for any Unicode symbol
            encoded = ch.encode("utf-16-le")
            for i in range(0, len(encoded), 2):
                code_unit = int.from_bytes(encoded[i : i + 2], "little")
                events.append(self._unicode_event(code_unit, key_up=False))
                events.append(self._unicode_event(code_unit, key_up=True))

        if not events:
            return

        batch_size = 256
        for start in range(0, len(events), batch_size):
            chunk = events[start : start + batch_size]
            arr = (INPUT * len(chunk))(*chunk)
            sent = user32.SendInput(len(chunk), arr, ctypes.sizeof(INPUT))
            if sent != len(chunk):
                err = ctypes.get_last_error()
                logger.warning("SendInput sent %d/%d events (winerr=%s)", sent, len(chunk), err)

    @staticmethod
    def _unicode_event(code_unit: int, key_up: bool) -> INPUT:
        flags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if key_up else 0)
        return INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(wVk=0, wScan=code_unit, dwFlags=flags, time=0, dwExtraInfo=0),
        )

    @staticmethod
    def _vk_event(vk: int, key_up: bool) -> INPUT:
        flags = KEYEVENTF_KEYUP if key_up else 0
        return INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0),
        )

    def _paste_via_clipboard(self, text: str) -> None:
        """Fast paste via Windows clipboard + Ctrl+V (useful for very long paragraphs)."""
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        try:
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
        finally:
            root.destroy()

        events = [
            self._vk_event(VK_CONTROL, key_up=False),
            self._vk_event(VK_V, key_up=False),
            self._vk_event(VK_V, key_up=True),
            self._vk_event(VK_CONTROL, key_up=True),
        ]
        arr = (INPUT * len(events))(*events)
        user32.SendInput(len(events), arr, ctypes.sizeof(INPUT))
