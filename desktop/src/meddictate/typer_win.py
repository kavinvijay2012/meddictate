"""Native Windows cursor text injector using Win32 SendInput (KEYEVENTF_UNICODE).

Types directly into whichever application currently has keyboard focus
(Epic, Cerner, Athena, Microsoft Word, Chrome, Notepad, etc.) without
requiring accessibility hooks or external keyboard libraries.
"""

from __future__ import annotations

import ctypes
import logging
import re
import sys
import time
from ctypes import wintypes

from . import clipboard_win

logger = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    INPUT_KEYBOARD = 1
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_UNICODE = 0x0004
    VK_RETURN = 0x0D
    VK_CONTROL = 0x11
    VK_V = 0x56
    VK_C = 0x43
    VK_SHIFT = 0x10
    VK_LEFT = 0x25
    VK_RIGHT = 0x27
    VK_DELETE = 0x2E
    _EXTENDED_KEYS = {VK_LEFT, VK_RIGHT, VK_DELETE}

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
    user32.GetForegroundWindow.restype = wintypes.HWND

MAX_REPLACE = 1500  # characters back from the cursor
# Word and similar apps change these while typing
_SAME = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " ", "\u2013": "-", "\r": "\n", "\x0b": "\n"})


class WindowsCursorTyper:
    """Injects transcribed clinical text at the active Windows cursor position."""

    def __init__(self, mode: str = "sendinput") -> None:
        self.mode = mode
        self._window = None  # the window that was typed into last

    def type_text(self, text: str, append_space: bool = True) -> None:
        if not text:
            return
        payload = f"{text} " if (append_space and not text.endswith(("\n", " "))) else text

        if not IS_WINDOWS:
            logger.warning("WindowsCursorTyper called on non-Windows OS; skipping: %r", payload)
            return
        self._window = user32.GetForegroundWindow()

        if self.mode == "clipboard":
            self._paste_via_clipboard(payload)
        else:
            self._send_unicode_text(payload)

    def replace_mark(self, mark: str, word: str, distance: int) -> str:
        """Swap `mark` for `word`. Returns "" when done, or the reason nothing changed.

        `distance` is how many characters were typed after the mark. The text before the
        cursor is read back to find the mark, then the mark alone is selected and read
        again; only an exact match is ever typed over.
        """
        if not IS_WINDOWS:
            return "not Windows"
        if self._window is None or user32.GetForegroundWindow() != self._window:
            return "another window is in front"
        try:
            before = clipboard_win.read_text()
        except OSError:
            return "clipboard busy"
        if before is None:
            return "clipboard holds a picture or files"
        try:
            return self._swap_mark(mark, word, distance)
        except OSError:
            return "clipboard busy"
        finally:
            try:
                clipboard_win.copy_private(before)
            except OSError:
                logger.warning("Could not put the clipboard back")

    def _swap_mark(self, mark: str, word: str, distance: int) -> str:
        reach = min(len(mark) + distance + 80, MAX_REPLACE)
        self._tap(VK_LEFT, times=reach, holding=VK_SHIFT)
        seen = self._read_or_unselect(reach)
        if seen is None:
            return "the app did not let its text be read"
        seen = seen.translate(_SAME)
        found = seen.rfind(mark.translate(_SAME))
        if found < 0:
            return "the unclear word is not just before the cursor"
        after = seen[found + len(mark) :]
        # Web editors copy a new paragraph as two line breaks but cross it in one step
        for steps in dict.fromkeys((len(after), len(re.sub(r"\n+", "\n", after)))):
            self._tap(VK_LEFT, times=steps)
            self._tap(VK_LEFT, times=len(mark), holding=VK_SHIFT)
            selected = self._read_or_unselect(len(mark), keep=mark)
            if user32.GetForegroundWindow() != self._window:
                return "another window is in front"
            if selected is not None and selected.translate(_SAME) == mark.translate(_SAME):
                self._send_unicode_text(word)  # types over the selection
                self._tap(VK_RIGHT, times=steps)
                return ""
            self._tap(VK_RIGHT, times=steps)
        return "the unclear word could not be selected"

    def _read_or_unselect(self, size: int, keep: str | None = None) -> str | None:
        """Read what was just selected leftwards, then put the cursor back where it began.

        Apps disagree on what the right arrow does to a selection (plain Windows boxes do
        not jump to its end), so the selection is shrunk back to nothing instead.
        When the text is exactly `keep`, it stays selected.
        """
        try:
            seen = self._read_selection()
        except OSError:
            self._tap(VK_RIGHT, times=size, holding=VK_SHIFT)
            raise
        if seen is None:
            self._tap(VK_RIGHT, times=size, holding=VK_SHIFT)
            return None
        if keep is not None and seen.translate(_SAME) == keep.translate(_SAME):
            return seen
        # A paragraph break may be one step or two: take the fewest, then see what is left
        left: str | None = seen
        while left:
            fewest = len(re.sub(r"\n+", "\n", left))
            self._tap(VK_RIGHT, times=fewest, holding=VK_SHIFT)
            left = self._read_selection(tries=12) if fewest < len(left) else None
        return seen

    def _read_selection(self, tries: int = 80) -> str | None:
        count = clipboard_win.sequence_number()
        self._tap(VK_C, holding=VK_CONTROL)
        for _ in range(tries):
            time.sleep(0.025)
            if clipboard_win.sequence_number() != count:
                time.sleep(0.04)  # let the other app finish
                return clipboard_win.read_text()
        return None

    def _tap(self, key: int, times: int = 1, holding: int | None = None) -> None:
        events = [self._vk_event(holding, key_up=False)] if holding else []
        for _ in range(times):
            events += [self._vk_event(key, key_up=False), self._vk_event(key, key_up=True)]
        if not events:
            return
        if holding:
            events.append(self._vk_event(holding, key_up=True))
        user32.SendInput(len(events), (INPUT * len(events))(*events), ctypes.sizeof(INPUT))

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
        flags = (KEYEVENTF_KEYUP if key_up else 0) | (KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_KEYS else 0)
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
