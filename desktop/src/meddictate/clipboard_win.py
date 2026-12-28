"""Copy text on Windows without it reaching clipboard history or cloud sync."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002


def read_text() -> str | None:
    """Text on the clipboard: "" when it is empty, None when it holds something else (a picture, files)."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    if not user32.OpenClipboard(None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not user32.CountClipboardFormats():
            return ""
        handle = user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return None
        try:
            return ctypes.wstring_at(kernel32.GlobalLock(handle)).replace("\r\n", "\n")
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def sequence_number() -> int:
    """Changes every time anything is copied."""
    return ctypes.WinDLL("user32").GetClipboardSequenceNumber()


def copy_private(text: str) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalAlloc.restype = kernel32.GlobalLock.restype = wintypes.HGLOBAL
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalLock.argtypes = kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]

    def put(kind: int, data: bytes) -> None:
        handle = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
        ctypes.memmove(kernel32.GlobalLock(handle), data, len(data))
        kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(kind, handle):
            raise ctypes.WinError(ctypes.get_last_error())

    if not user32.OpenClipboard(None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        user32.EmptyClipboard()
        no = (0).to_bytes(4, "little")
        # Set the privacy flags first so no clipboard manager sees the text without them
        for name in ("ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory", "CanUploadToCloudClipboard"):
            put(user32.RegisterClipboardFormatW(name), no)
        put(_CF_UNICODETEXT, (text.replace("\r\n", "\n").replace("\n", "\r\n") + "\0").encode("utf-16-le"))
    finally:
        user32.CloseClipboard()
