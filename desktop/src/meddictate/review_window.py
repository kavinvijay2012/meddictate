"""Before/after window for the grammar cleanup, with a picker for unclear words."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox

from .clipboard_win import copy_private
from .note_cleanup import UNCLEAR, NoteCleaner, ensure_model, parse_options

_BG, _PANEL, _TEXT = "#0f172a", "#0b1220", "#e2e8f0"


class ReviewWindow:
    def __init__(self, root: tk.Tk, note: str, models_dir: Path, make_cleaner: Callable[[Path], NoteCleaner] = NoteCleaner) -> None:
        self._models_dir, self._make_cleaner = models_dir, make_cleaner
        self._results: queue.Queue = queue.Queue()
        self._ranked: dict[str, list[str]] = {}
        self._closed = threading.Event()

        self.window = tk.Toplevel(root)
        self.window.title("Clean up note")
        self.window.geometry("900x560")
        self.window.minsize(640, 400)
        self.window.configure(bg=_BG)
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        self.status = tk.StringVar(value="Getting ready...")
        tk.Label(self.window, textvariable=self.status, bg=_BG, fg="#cbd5e1", font=("Segoe UI", 10), anchor="w",
                 justify="left", wraplength=860).pack(fill="x", padx=16, pady=(12, 6))

        buttons = tk.Frame(self.window, bg=_BG)
        buttons.pack(side="bottom", fill="x", padx=16, pady=12)
        self.copy_button = tk.Button(buttons, text="Copy cleaned note", command=self.copy, state="disabled", bg="#0ea5e9",
                                     fg="white", relief="flat", font=("Segoe UI", 10, "bold"), padx=14, pady=6)
        self.copy_button.pack(side="left")
        tk.Button(buttons, text="Close", command=self.close, bg="#334155", fg="#f8fafc", relief="flat",
                  font=("Segoe UI", 10), padx=14, pady=6).pack(side="right")

        panes = tk.Frame(self.window, bg=_BG)
        panes.pack(fill="both", expand=True, padx=16)
        panes.columnconfigure((0, 1), weight=1, uniform="pane")
        panes.rowconfigure(1, weight=1)
        self.before = self._pane(panes, 0, "What you said")
        self.after = self._pane(panes, 1, "Cleaned up (you can edit this)")
        self.before.insert("1.0", note.strip())
        self.before.configure(state="disabled")

        threading.Thread(target=self._work, args=(note,), daemon=True).start()
        self.window.after(100, self._poll)

    @staticmethod
    def _pane(parent: tk.Frame, column: int, title: str) -> tk.Text:
        tk.Label(parent, text=title, bg=_BG, fg="#94a3b8", font=("Segoe UI", 9, "bold"), anchor="w").grid(
            row=0, column=column, sticky="w", padx=(0 if column == 0 else 8, 0))
        box = tk.Text(parent, wrap="word", bg=_PANEL, fg=_TEXT, insertbackground=_TEXT, font=("Segoe UI", 11), relief="flat",
                      padx=12, pady=10, width=10, height=5)
        box.grid(row=1, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
        box.tag_configure("changed", background="#14532d")
        box.tag_configure("kept", background="#713f12")
        box.tag_configure("unclear", background="#7f1d1d", underline=True)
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
        parts = [f"{changed} sentence{'s' * (changed != 1)} changed (green)."]
        if kept:
            parts.append(f"{kept} left as dictated because the fix might have changed a fact (yellow).")
        if marks:
            parts.append(f"{marks} unclear (red): click to choose.")
        self.status.set(" ".join(parts) + " Read it all before you use it.")
        self.copy_button.configure(state="normal")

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
            menu = tk.Menu(self.window, tearoff=False)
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
