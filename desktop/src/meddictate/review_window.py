"""Before/after window for the grammar cleanup, with a picker for unclear words."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox

from . import theme
from .clipboard_win import copy_private
from .note_cleanup import UNCLEAR, NoteCleaner, ensure_model, parse_options
from .theme import CANARY, CEIL, CEIL_SOFT, GREY, INK, PINK, SHEET, px


class ReviewWindow:
    def __init__(self, root: tk.Tk, note: str, models_dir: Path, make_cleaner: Callable[[Path], NoteCleaner] = NoteCleaner) -> None:
        self._models_dir, self._make_cleaner = models_dir, make_cleaner
        self._results: queue.Queue = queue.Queue()
        self._ranked: dict[str, list[str]] = {}
        self._closed = threading.Event()

        self.window = tk.Toplevel(root)
        self.window.title("Clean up note")
        theme.place_window(self.window, 980, 620, 680, 420)
        self.window.configure(bg=SHEET)
        theme.tint_title_bar(self.window)
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        self.status = tk.StringVar(value="Getting ready...")
        status = tk.Label(self.window, textvariable=self.status, bg=CEIL, fg=INK, font=theme.ui(11), anchor="w",
                          justify="left", padx=px(24), pady=px(12))
        status.pack(fill="x")
        status.bind("<Configure>", lambda e: status.configure(wraplength=max(e.width - px(48), 1)))

        buttons = tk.Frame(self.window, bg=SHEET)
        buttons.pack(side="bottom", fill="x", padx=px(24), pady=px(14))
        self.copy_button = theme.Button(buttons, "Copy cleaned note", self.copy, "main")
        self.copy_button.set_enabled(False)
        self.copy_button.pack(side="right")
        theme.Button(buttons, "Close", self.close).pack(side="right", padx=px(8))

        panes = tk.Frame(self.window, bg=SHEET)
        panes.pack(fill="both", expand=True, padx=(px(24), px(6)))
        panes.columnconfigure((0, 1), weight=1, uniform="pane")
        panes.rowconfigure(1, weight=1)
        self.before = self._pane(panes, 0, "What you said")
        self.after = self._pane(panes, 1, "Cleaned up, and yours to edit")
        self.before.insert("1.0", note.strip())
        self.before.configure(state="disabled")

        threading.Thread(target=self._work, args=(note,), daemon=True).start()
        self.window.after(100, self._poll)

    @staticmethod
    def _pane(parent: tk.Frame, column: int, title: str) -> tk.Text:
        left = 0 if column == 0 else px(20)
        tk.Label(parent, text=title, bg=SHEET, fg=GREY if column == 0 else INK, font=theme.strong(11), anchor="w").grid(
            row=0, column=column, sticky="w", padx=(left, 0), pady=(px(16), px(6)))
        frame, box = theme.scrolling_text(parent, theme.note(13), fg=GREY if column == 0 else INK)
        frame.grid(row=1, column=column, sticky="nsew", padx=(left, 0))
        box.tag_configure("changed", background=CEIL_SOFT)
        box.tag_configure("kept", background=PINK)
        box.tag_configure("unclear", background=CANARY, underline=True)
        box.tag_raise("sel")
        return box

    def _work(self, note: str) -> None:
        def progress(done: int, total: int) -> None:
            self._results.put(("progress", (done, total)))
            if self._closed.is_set():
                raise InterruptedError

        try:
            cleaner = self._make_cleaner(ensure_model(self._models_dir))
            lines = cleaner.clean(note, progress)
            ranked = {}
            for sentence in (s.after for line in lines for s in line):
                for match in UNCLEAR.finditer(sentence):
                    ranked[match[0]] = cleaner.rank_options(sentence, match[0])
            self._results.put(("done", (lines, ranked)))
        except InterruptedError:
            pass
        except Exception as exc:
            self._results.put(("error", str(exc)))

    def _poll(self) -> None:
        if self._closed.is_set():
            return
        while not self._results.empty():
            kind, value = self._results.get()
            if kind == "progress":
                self.status.set(f"Checking sentence {value[0]} of {value[1]}...")
            elif kind == "error":
                self.status.set(f"The cleanup did not work: {value}")
            else:
                self._show(*value)
        self.window.after(100, self._poll)

    def _show(self, lines: list, ranked: dict[str, list[str]]) -> None:
        self._ranked = ranked
        changed = kept = 0
        for number, line in enumerate(lines):
            if number:
                self.after.insert("end", "\n")
            for index, sentence in enumerate(line):
                tag = "kept" if sentence.rejected else "changed" if sentence.after != sentence.before else ""
                changed += tag == "changed"
                kept += tag == "kept"
                self.after.insert("end", (" " if index else ""))
                self.after.insert("end", sentence.after, tag)
        marks = self._link_marks()
        parts = [f"{changed} sentence{'s' * (changed != 1)} changed (blue)."]
        if kept:
            parts.append(f"{kept} left as dictated because the fix might have changed a fact (pink).")
        if marks:
            parts.append(f"{marks} unclear (yellow): click to choose.")
        self.status.set(" ".join(parts) + " Read it all before you use it.")
        self.copy_button.set_enabled(True)

    def _link_marks(self) -> int:
        self.after.tag_remove("unclear", "1.0", "end")
        text, count = self.after.get("1.0", "end-1c"), 0
        for count, match in enumerate(UNCLEAR.finditer(text), 1):
            self.after.tag_add("unclear", f"1.0+{match.start()}c", f"1.0+{match.end()}c")
        self.after.tag_bind("unclear", "<Button-1>", self._choose)
        return count

    def _choose(self, event: tk.Event) -> str:
        spot = len(self.after.get("1.0", self.after.index(f"@{event.x},{event.y}")))
        match = next((m for m in UNCLEAR.finditer(self.after.get("1.0", "end-1c")) if m.start() <= spot < m.end()), None)
        if match:
            menu = tk.Menu(self.window, tearoff=False, font=theme.ui(11))
            for option in self._ranked.get(match[0]) or parse_options(match[0]):
                menu.add_command(label=option, command=lambda o=option: self.resolve(match.start(), match.end(), o))
            menu.add_separator()
            menu.add_command(label="Something else (type it)", command=lambda: self.resolve(match.start(), match.end(), ""))
            menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def resolve(self, start: int, end: int, word: str) -> None:
        """Replace one unclear mark with the clinician's choice."""
        self.after.delete(f"1.0+{start}c", f"1.0+{end}c")
        self.after.insert(f"1.0+{start}c", word)
        self.after.mark_set("insert", f"1.0+{start + len(word)}c")
        self.after.focus_set()
        self._link_marks()

    def copy(self) -> None:
        text = self.after.get("1.0", "end-1c").strip()
        left = len(UNCLEAR.findall(text))
        if left and not messagebox.askyesno(
            "Unclear words left", f"{left} unclear word(s) have not been chosen yet. Copy anyway?", parent=self.window
        ):
            return
        try:
            copy_private(text)
        except OSError as exc:
            self.status.set(f"Could not copy: {exc}")
            return
        self.status.set("Copied. Paste it over the dictated text, then read it once more before signing.")

    def close(self) -> None:
        self._closed.set()
        self.window.destroy()
