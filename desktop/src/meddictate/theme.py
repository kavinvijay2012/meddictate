"""Colours, type and controls shared by the MedDictate windows.

The frame is ceil blue, the colour of hospital scrubs, and the note is a white sheet set into
it. Red is kept for one meaning only: the microphone is live.
"""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
import tkinter.font as tkfont
from collections.abc import Callable
from functools import lru_cache
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

CEIL = "#9DABD8"  # the frame
CEIL_SOFT = "#C9D2EC"  # quiet buttons on the frame
CEIL_PALE = "#E6EAF6"  # quiet buttons and highlights on the sheet
INK = "#18214A"
INK_SOFT = "#2F3A6B"  # secondary text on the frame
GREY = "#5B6488"  # secondary text on the sheet
SHEET = "#FFFFFF"
CANARY = "#FFE372"  # unclear words
PINK = "#F9D3DA"  # left as dictated
LIVE = "#C22F2A"

MAIN_MIN = (760, 650)  # the smallest main window that shows every setting

_scale = 1.0
_families: frozenset[str] = frozenset()


def sharpen() -> None:
    """Ask Windows for real pixels, so text is not blurry on scaled displays. Call before Tk()."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def px(size: float) -> int:
    """A size in pixels at 100% display scaling."""
    return round(size * _scale)


def _pick(size: int, *names: str) -> tuple[str, int]:
    return next((n for n in names if n in _families), "Segoe UI"), size


def ui(size: int = 10) -> tuple[str, int]:
    return _pick(size, "Segoe UI Variable Text", "Segoe UI")


def strong(size: int = 10) -> tuple[str, int]:
    return _pick(size, "Segoe UI Variable Text Semibold", "Segoe UI Semibold")


def heading(size: int = 16) -> tuple[str, int]:
    return _pick(size, "Segoe UI Variable Display Semib", "Segoe UI Semibold")


def note(size: int = 14) -> tuple[str, int]:
    """Dictated words get their own typeface, so they never look like part of the app.

    It must have full-height numerals: in Sitka or Georgia, "10 mg" reads like "io mg".
    """
    return _pick(size, "Cambria")


def setup(root: tk.Tk) -> None:
    global _scale, _families
    # Follow the display scaling, but only as far as the main window still fits on the screen
    room = min((root.winfo_screenwidth() - 20) / MAIN_MIN[0], (root.winfo_screenheight() - 90) / MAIN_MIN[1])
    _scale = min(root.winfo_fpixels("1i") / 96, room)
    root.tk.call("tk", "scaling", _scale * 96 / 72)
    _families = frozenset(tkfont.families(root))
    _shape.cache_clear()
    for option in ("borderWidth", "padX", "padY"):
        root.option_add(f"*Label.{option}", 0)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        "TCombobox", padding=(px(8), px(5)), arrowsize=px(14), borderwidth=0, relief="flat",
        foreground=INK, background=SHEET, arrowcolor=INK, bordercolor=SHEET, lightcolor=SHEET, darkcolor=SHEET,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", SHEET)],
        background=[("active", CEIL_PALE)],
        foreground=[("readonly", INK)],
        selectbackground=[("readonly", SHEET)],
        selectforeground=[("readonly", INK)],
        bordercolor=[("focus", INK)],
        lightcolor=[("focus", INK)],
        darkcolor=[("focus", INK)],
    )
    for option, value in {
        "font": ui(10), "background": SHEET, "foreground": INK, "selectBackground": CEIL, "selectForeground": INK,
        "borderWidth": 0, "highlightThickness": 0,
    }.items():
        root.option_add(f"*TCombobox*Listbox.{option}", value)
    style.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
        ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
    style.configure(
        "Vertical.TScrollbar", troughcolor=SHEET, background=CEIL_SOFT, bordercolor=SHEET, lightcolor=CEIL_SOFT,
        darkcolor=CEIL_SOFT, arrowcolor=SHEET, relief="flat", gripcount=0, width=px(10), arrowsize=px(10),
    )
    style.map("Vertical.TScrollbar", background=[("disabled", SHEET), ("active", CEIL)], arrowcolor=[("disabled", SHEET)])


def place_window(window: tk.Tk | tk.Toplevel, width: int, height: int, min_width: int, min_height: int) -> None:
    """Size a window, but never larger than the screen."""
    room_w, room_h = window.winfo_screenwidth() - 20, window.winfo_screenheight() - 90
    window.minsize(min(px(min_width), room_w), min(px(min_height), room_h))
    window.geometry(f"{min(px(width), room_w)}x{min(px(height), room_h)}")


def tint_title_bar(window: tk.Tk | tk.Toplevel, colour: str = CEIL) -> None:
    """Continue the frame into the title bar (Windows 11; older versions ignore it)."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        handle = ctypes.windll.user32.GetParent(window.winfo_id())
        for attribute, value in ((35, colour), (36, INK)):  # caption and caption text
            red, green, blue = window.winfo_rgb(value)
            colorref = ctypes.c_int(red >> 8 | (green >> 8) << 8 | (blue >> 8) << 16)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(handle, attribute, ctypes.byref(colorref), 4)
    except (AttributeError, OSError):
        pass


@lru_cache(maxsize=256)
def _shape(width: int, height: int, fill: str, behind: str, ring: str = "", knob: int = -1) -> ImageTk.PhotoImage:
    """A smooth rounded rectangle, with an optional focus ring or switch knob."""
    big = 4
    image = Image.new("RGB", (width * big, height * big), behind)
    draw = ImageDraw.Draw(image)
    radius = height * big // 2 if knob >= 0 else px(7) * big
    edge = (width * big - 1, height * big - 1)
    draw.rounded_rectangle((0, 0, *edge), radius, fill=fill)
    if ring:
        gap = px(3) * big
        draw.rounded_rectangle((gap, gap, edge[0] - gap, edge[1] - gap), radius - gap, outline=ring, width=px(2) * big)
    if knob >= 0:
        inset = px(3) * big
        size = height * big - 2 * inset
        left = inset + knob * (width * big - 2 * inset - size)
        draw.ellipse((left, inset, left + size, inset + size), fill=SHEET)
    return ImageTk.PhotoImage(image.resize((width, height), Image.LANCZOS))


class _Control(tk.Label):
    """A drawn control that works with the mouse, Tab, Space and Enter."""

    def __init__(self, parent: tk.Misc, text: str, **options) -> None:
        self._behind = parent["bg"]
        self._enabled = True
        self._over = self._focused = False
        super().__init__(parent, text=text, fg=INK, bg=self._behind, cursor="hand2", takefocus=True, **options)
        for event, name, value in (
            ("<Enter>", "_over", True), ("<Leave>", "_over", False),
            ("<FocusIn>", "_focused", True), ("<FocusOut>", "_focused", False),
        ):
            self.bind(event, lambda _e, n=name, v=value: self._mark(n, v))
        self.bind("<ButtonRelease-1>", self._released)
        self.bind("<space>", lambda _e: self.press())
        self.bind("<Return>", lambda _e: self.press())

    def _released(self, event: tk.Event) -> None:
        if 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
            self.press()

    def _mark(self, name: str, value: bool) -> None:
        setattr(self, name, value)
        self._draw()

    def press(self) -> None:
        raise NotImplementedError

    def _draw(self) -> None:
        raise NotImplementedError


class Button(_Control):
    """A rounded button. `kind` is main (dark), quiet (tinted) or plain (text only)."""

    def __init__(self, parent: tk.Misc, text: str, command: Callable[[], object], kind: str = "quiet") -> None:
        super().__init__(parent, text, font=strong(10), compound="center")
        quiet = CEIL_SOFT if self._behind == CEIL else CEIL_PALE
        self._fill, self._hover, self._text = {
            "main": (INK, INK_SOFT, SHEET),
            "quiet": (quiet, CEIL_PALE if quiet == CEIL_SOFT else CEIL_SOFT, INK),
            "plain": (self._behind, quiet, INK),
        }[kind]
        self._action = command
        self._draw()

    def press(self) -> None:
        if self._enabled:
            self._action()

    def _draw(self) -> None:
        width = tkfont.Font(self, font=self["font"]).measure(self["text"]) + px(26)
        fill = self._hover if self._over and self._enabled else self._fill
        text = self._text
        if not self._enabled:
            fill, text = CEIL_PALE, GREY
        self._image = _shape(width, px(34), fill, self._behind, text if self._focused else "")
        self.configure(image=self._image, fg=text)

    def set_text(self, text: str) -> None:
        self.configure(text=text)
        self._draw()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow", takefocus=enabled)
        self._draw()


class Switch(_Control):
    """An on/off switch with its label, following a BooleanVar."""

    def __init__(self, parent: tk.Misc, text: str, variable: tk.BooleanVar, command: Callable[[], object]) -> None:
        super().__init__(parent, "  " + text, font=ui(10), compound="left", anchor="w", pady=px(5))
        self._variable, self._action = variable, command
        variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def press(self) -> None:
        self._variable.set(not self._variable.get())
        self._action()

    def _draw(self) -> None:
        on = self._variable.get()
        self._image = _shape(px(38), px(22), INK if on else "#6F7DB0", self._behind, knob=int(on))
        words = strong(10) if self._focused else ui(10)
        self.configure(image=self._image, font=(*words, "underline") if self._focused else words)


def scrolling_text(parent: tk.Misc, font: tuple[str, int], **options) -> tuple[tk.Frame, tk.Text]:
    """A sheet of text whose scrollbar shows only when there is more to read."""
    frame = tk.Frame(parent, bg=SHEET)
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    settings = {
        "wrap": "word", "relief": "flat", "bd": 0, "highlightthickness": 0, "bg": SHEET, "fg": INK,
        "insertbackground": INK, "selectbackground": CEIL, "selectforeground": INK, "width": 10, "height": 4,
        "spacing2": px(4), "spacing3": px(4), **options,
    }
    box = tk.Text(frame, font=font, **settings)
    box.grid(row=0, column=0, sticky="nsew")
    # The bar keeps its place when hidden, otherwise the text would rewrap and flicker
    frame.columnconfigure(1, minsize=px(16))
    bar = ttk.Scrollbar(frame, orient="vertical", command=box.yview)

    def _moved(first: str, last: str) -> None:
        bar.set(first, last)
        if float(first) <= 0 and float(last) >= 1:
            bar.grid_remove()
        else:
            bar.grid(row=0, column=1, sticky="ns")

    box.configure(yscrollcommand=_moved)
    return frame, box
