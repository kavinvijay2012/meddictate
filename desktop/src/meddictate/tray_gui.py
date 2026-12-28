"""Windows background system tray app + collapsible QR/Status window.

Runs quietly in the Windows taskbar system tray. Closing the window hides it
back to the tray so dictation keeps working in the background. Right-click the
tray icon to show the QR code, toggle auto-typing, switch specialty, or quit.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable

import pystray
from PIL import Image, ImageDraw, ImageTk

from . import preferences, theme
from .config import AVAILABLE_MODELS, COHERE_MODEL_ID, PARAKEET_MODEL_ID, PHONE_AI_MODEL_ID, SHERPA_MODEL_ID
from .config import SPECIALTY_PROMPTS, Settings
from .note_cleanup import DOWNLOAD_SIZE, UNCLEAR, NoteCleaner, ensure_model, model_folder
from .pairing import PairingSession
from .review_window import ReviewWindow
from .server import DictationServer
from .theme import CANARY, CEIL, GREY, INK, INK_SOFT, LIVE, SHEET, px

MODEL_LABELS = {
    COHERE_MODEL_ID: "Cohere Nano (default)",
    PARAKEET_MODEL_ID: "Parakeet v2",
    "base.en": "Whisper Base",
    "tiny.en": "Whisper Tiny",
    "distil-small.en": "Whisper Small (distilled)",
    "small.en": "Whisper Small",
    "medium.en": "Whisper Medium",
    "large-v3-turbo": "Whisper Large v3 Turbo",
    SHERPA_MODEL_ID: "Sherpa Instant",
    PHONE_AI_MODEL_ID: "On the iPhone",
}

STEPS = (
    ("Scan the code with your iPhone camera", "The first time, Safari warns about the connection. "
     "Tap Show Details, then visit this website."),
    ("Tap Start dictating on the phone", "Allow the microphone if it asks."),
    ("Click where the text should go", "Epic, Word, a browser, any app. Then talk, and MedDictate types as you speak."),
)


def _make_tray_icon_image(active: bool = False) -> Image.Image:
    """Draw the microphone icon: ceil blue, or red while the microphone is live."""
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    mark = SHEET if active else INK
    draw.rounded_rectangle((8, 8, 248, 248), radius=64, fill=LIVE if active else CEIL)
    draw.rounded_rectangle((98, 48, 158, 146), radius=30, fill=mark)
    draw.arc((70, 74, 186, 182), start=0, end=180, fill=mark, width=17)
    draw.line((128, 180, 128, 212), fill=mark, width=17)
    return img.resize((64, 64), Image.LANCZOS)


class MedDictateTrayApp:
    def __init__(
        self,
        settings: Settings,
        pairing: PairingSession,
        server: DictationServer,
        on_quit: Callable[[], None] | None = None,
        start_minimized: bool = False,
    ) -> None:
        self.settings = settings
        self.pairing = pairing
        self.server = server
        self.on_quit = on_quit
        self._note = ""  # dictated text, kept in memory only until the log is cleared
        self.start_minimized = start_minimized

        self._events: queue.Queue[dict] = queue.Queue()
        self.server.on_event = self._events.put
        self._tray_icon: pystray.Icon | None = None
        self._qr_for_camera = True
        self._downloading_grammar = False

        self._phones = 0

        theme.sharpen()
        self.root = tk.Tk()
        theme.setup(self.root)
        self.root.title("MedDictate")
        self._window_icon = ImageTk.PhotoImage(_make_tray_icon_image())
        self.root.iconphoto(True, self._window_icon)
        theme.place_window(self.root, 980, 700, *theme.MAIN_MIN)
        self.root.configure(bg=CEIL)
        theme.tint_title_bar(self.root)
        # Closing the window minimizes to the system tray instead of exiting
        self.root.protocol("WM_DELETE_WINDOW", self.hide_window)
        self._build_ui()

    def _build_ui(self) -> None:
        panel = tk.Frame(self.root, bg=CEIL, width=px(296))
        panel.pack(side="left", fill="y")
        panel.pack_propagate(False)
        self._build_panel(panel)

        sheet = tk.Frame(self.root, bg=SHEET)
        sheet.pack(side="left", fill="both", expand=True)
        self._build_sheet(sheet)

    def _build_panel(self, panel: tk.Frame) -> None:
        """The frame beside the note: status, pairing and settings."""
        side = px(20)

        self.status_var = tk.StringVar()
        self.status_label = tk.Label(
            panel, textvariable=self.status_var, font=theme.heading(15), anchor="w", justify="left",
            wraplength=px(256), padx=side, pady=px(14),
        )
        self.status_label.pack(fill="x")

        # Packed from the bottom first, so they are never clipped on a small screen
        footer = tk.Frame(panel, bg=CEIL)
        footer.pack(side="bottom", fill="x", padx=px(8), pady=(0, px(10)))
        theme.Button(footer, "Privacy and licenses", self.show_privacy_dialog, "plain").pack(side="left")
        theme.Button(footer, "Quit", self.quit_app, "plain").pack(side="right")
        tk.Label(
            panel, text="Closing this window keeps MedDictate on.", font=theme.ui(9), fg=INK_SOFT, bg=CEIL,
            wraplength=px(256), justify="left", anchor="w",
        ).pack(side="bottom", fill="x", padx=side, pady=(0, px(6)))

        self.pair_box = tk.Frame(panel, bg=CEIL)
        self.pair_box.pack(fill="x", padx=side)
        self.qr_label = tk.Label(self.pair_box, bg=SHEET, bd=0)
        self.qr_label.pack(anchor="w")
        self.qr_title_var = tk.StringVar()
        tk.Label(
            self.pair_box, textvariable=self.qr_title_var, font=theme.strong(10), fg=INK, bg=CEIL, anchor="w",
            justify="left", wraplength=px(256),
        ).pack(fill="x", pady=(px(8), 0))
        tk.Label(
            self.pair_box, text=f"Use the same Wi-Fi as this PC ({self.pairing.host}).", font=theme.ui(9), fg=INK_SOFT,
            bg=CEIL, anchor="w", justify="left", wraplength=px(256),
        ).pack(fill="x")
        self.qr_mode_btn = theme.Button(self.pair_box, "", self._toggle_qr_mode)
        self.qr_mode_btn.pack(anchor="w", pady=(px(8), 0))
        self._refresh_qr()

        self.show_code_btn = theme.Button(panel, "Show pairing code", self._show_code)

        self.settings_box = tk.Frame(panel, bg=CEIL)
        self.settings_box.pack(fill="x", padx=side, pady=(px(16), 0))

        self.specialty_var = tk.StringVar(value=self.settings.specialty.capitalize())
        self._menu("Specialty", self.specialty_var, [s.capitalize() for s in SPECIALTY_PROMPTS], self._on_specialty_change)

        self._models = {
            MODEL_LABELS.get(m, Path(m).name or m): m
            for m in dict.fromkeys([self.settings.model_name_or_path, *AVAILABLE_MODELS])
        }
        current = next(label for label, m in self._models.items() if m == self.settings.model_name_or_path)
        self.model_choice_var = tk.StringVar(value=current)
        self._menu("Speech model", self.model_choice_var, list(self._models), self._on_model_change)
        self.model_var = tk.StringVar(value="Loading...")
        tk.Label(
            self.settings_box, textvariable=self.model_var, font=theme.ui(9), fg=INK_SOFT, bg=CEIL, anchor="w",
        ).pack(fill="x", pady=(px(3), px(8)))

        self.auto_type_var = tk.BooleanVar(value=self.settings.auto_type_enabled)
        self.mark_unclear_var = tk.BooleanVar(value=self.settings.mark_unclear)
        self.auto_clean_var = tk.BooleanVar(value=self.settings.auto_clean)
        for text, variable, command in (
            ("Type at the cursor", self.auto_type_var, self._on_toggle_autotype),
            ("Mark unclear words", self.mark_unclear_var, self._on_toggle_mark_unclear),
            ("Fix grammar", self.auto_clean_var, self._on_toggle_auto_clean),
        ):
            theme.Switch(self.settings_box, text, variable, command).pack(fill="x")

        self._show_phone_state()

    def _menu(self, title: str, variable: tk.StringVar, choices: list[str], on_change: Callable) -> None:
        tk.Label(self.settings_box, text=title, font=theme.strong(10), fg=INK, bg=CEIL, anchor="w").pack(fill="x")
        menu = ttk.Combobox(
            self.settings_box, textvariable=variable, values=choices, state="readonly", font=theme.ui(10),
            height=len(choices),
        )
        menu.pack(fill="x", pady=(px(3), px(8)))
        menu.bind("<<ComboboxSelected>>", on_change)
        # Scrolling past a closed menu must not change the model or specialty
        menu.bind("<MouseWheel>", lambda _e: "break")

    def _build_sheet(self, sheet: tk.Frame) -> None:
        """The dictated note, with one line of messages under it."""
        side = px(32)
        top = tk.Frame(sheet, bg=SHEET)
        top.pack(fill="x", padx=(side, px(20)), pady=(px(14), px(10)))
        tk.Label(top, text="Dictated note", font=theme.heading(15), fg=INK, bg=SHEET).pack(side="left")
        self.clean_btn = theme.Button(top, "Clean up note", self.clean_up_note, "main")
        self.clean_btn.pack(side="right")
        self.clear_btn = theme.Button(top, "Clear", self.clear_log)
        self.clear_btn.pack(side="right", padx=px(8))

        strip = tk.Frame(sheet, bg=SHEET)
        strip.pack(side="bottom", fill="x", padx=(side, px(20)), pady=(px(6), px(12)))
        self.activity_btn = theme.Button(strip, "Show activity", self._toggle_activity, "plain")
        self.activity_btn.pack(side="right")
        self.message_var = tk.StringVar()
        message = tk.Label(
            strip, textvariable=self.message_var, font=theme.ui(10), fg=GREY, bg=SHEET, anchor="w", justify="left",
        )
        message.pack(side="left", fill="x", expand=True)
        message.bind("<Configure>", lambda e: message.configure(wraplength=max(e.width - px(8), 1)))
        self._last_message = ""

        self.activity_frame, self.log_box = theme.scrolling_text(sheet, theme.ui(9), fg=GREY, height=8, spacing2=0)
        self.log_box.configure(state="disabled")

        self.note_area = tk.Frame(sheet, bg=SHEET)
        self.note_area.pack(fill="both", expand=True, padx=(side, px(6)))
        self.note_frame, self.note_box = theme.scrolling_text(self.note_area, theme.note())
        self.note_box.tag_configure("untyped", foreground=GREY)
        self.note_box.tag_configure("fixed", underline=True, underlinefg=CEIL)
        self.note_box.tag_configure("unclear", background=CANARY)
        self.note_box.tag_raise("sel")
        self.note_box.configure(state="disabled")

        self.steps_frame = tk.Frame(self.note_area, bg=SHEET)
        self.steps_frame.columnconfigure(1, weight=1)
        for number, (title, detail) in enumerate(STEPS):
            tk.Label(self.steps_frame, text=str(number + 1), font=theme.heading(20), fg=INK_SOFT, bg=SHEET).grid(
                row=number * 2, column=0, rowspan=2, sticky="n", padx=(0, px(18)))
            tk.Label(self.steps_frame, text=title, font=theme.strong(12), fg=INK, bg=SHEET, anchor="w").grid(
                row=number * 2, column=1, sticky="ew", pady=(px(5), 0))
            text = tk.Label(self.steps_frame, text=detail, font=theme.ui(10), fg=GREY, bg=SHEET, anchor="w", justify="left")
            text.grid(row=number * 2 + 1, column=1, sticky="ew", pady=(px(2), px(20)))
            text.bind("<Configure>", lambda e, t=text: t.configure(wraplength=min(max(e.width, 1), px(440))))
        self._show_note()

    def _show_note(self) -> None:
        """Show the note, or the first steps while there is none."""
        shown, hidden = self.note_frame, self.steps_frame
        if not self._note:
            shown, hidden = hidden, shown
        hidden.pack_forget()
        shown.pack(fill="both", expand=True, pady=(px(10), 0) if shown is self.steps_frame else 0)
        self.clean_btn.set_enabled(bool(self._note))
        self.clear_btn.set_enabled(bool(self._note))

    def _add_to_note(self, evt: dict) -> None:
        text = evt["formatted"]
        spaced = text + ("" if text.endswith("\n") else " ")
        self._note += spaced
        self._show_note()
        box = self.note_box
        reading_back = box.yview()[1] < 0.999
        tags = [] if evt.get("typed") else ["untyped"]
        start = box.index("end-1c")
        box.configure(state="normal")
        box.insert("end", text, tags)
        box.insert("end", spaced[len(text):])
        if evt.get("said"):
            hover = f"said{start}"
            for tag in ("fixed", hover):
                box.tag_add(tag, start, f"{start}+{len(text)}c")
            box.tag_bind(hover, "<Enter>", lambda _e, said=evt["said"]: self.message_var.set(f"You said: {said}"))
            box.tag_bind(hover, "<Leave>", lambda _e: self.message_var.set(self._last_message))
        for mark in UNCLEAR.finditer(text):
            box.tag_add("unclear", f"{start}+{mark.start()}c", f"{start}+{mark.end()}c")
        box.configure(state="disabled")
        if not reading_back:
            box.see("end")

    def _correct_note(self, old: str, word: str) -> None:
        """Mirror a "correct word" command in the note."""
        before, found, after = self._note.rpartition(old)
        if not found:
            return
        self._note = before + word + after
        start, end = f"1.0+{len(before)}c", f"1.0+{len(before) + len(old)}c"
        tags = [t for t in self.note_box.tag_names(start) if t != "unclear"]
        self.note_box.configure(state="normal")
        self.note_box.delete(start, end)
        self.note_box.insert(start, word, tags)
        self.note_box.configure(state="disabled")

    def _say(self, message: str) -> None:
        """Show a message under the note and keep it in the activity list."""
        self._last_message = message
        self.message_var.set(message)
        self._append_log(message + "\n")

    def _toggle_activity(self) -> None:
        if self.activity_frame.winfo_manager():
            self.activity_frame.pack_forget()
            self.activity_btn.set_text("Show activity")
        else:
            self.activity_frame.pack(side="bottom", fill="x", padx=(px(32), px(6)), before=self.note_area)
            self.activity_btn.set_text("Hide activity")
            self.log_box.see("end")

    def _show_status(self, text: str, live: bool = False) -> None:
        self.status_var.set(text)
        self.status_label.configure(bg=LIVE if live else CEIL, fg=SHEET if live else INK)
        self._set_tray_active(live)

    def _show_phone_state(self) -> None:
        """The pairing code makes way once a phone is connected."""
        if self._phones:
            count = f" ({self._phones})" if self._phones > 1 else ""
            self._show_status(f"iPhone connected{count}")
            self.pair_box.pack_forget()
            self.show_code_btn.pack(anchor="w", padx=px(20), pady=(px(16), 0), before=self.settings_box)
        else:
            self._show_status("Waiting for your iPhone")
            self._show_code()

    def _show_code(self) -> None:
        self.show_code_btn.pack_forget()
        self.pair_box.pack(fill="x", padx=px(20), before=self.settings_box)

    def _refresh_qr(self) -> None:
        # Whole pixels per square, so the code stays sharp
        qr_img = self.pairing.to_pil_image(box_size=max(3, int(px(4.4))), for_camera=self._qr_for_camera)
        self._qr_photo = ImageTk.PhotoImage(qr_img)
        self.qr_label.configure(image=self._qr_photo)
        if self._qr_for_camera:
            self.qr_title_var.set("Scan with your iPhone camera")
            self.qr_mode_btn.set_text("Use the iOS app instead")
        else:
            self.qr_title_var.set("Scan inside the MedDictate iOS app")
            self.qr_mode_btn.set_text("Use the iPhone camera instead")

    def _toggle_qr_mode(self) -> None:
        self._qr_for_camera = not self._qr_for_camera
        self._refresh_qr()

    def _on_specialty_change(self, _event=None) -> None:
        self.settings.specialty = self.specialty_var.get().lower()
        self.server.formatter.set_specialty(self.settings.specialty)
        preferences.save(specialty=self.settings.specialty)
        self._say(f"Specialty changed to {self.settings.specialty}.")

    def _on_model_change(self, _event=None) -> None:
        label = self.model_choice_var.get()
        new_model = self._models[label]
        self.settings.model_name_or_path = new_model
        preferences.save(model=new_model)
        self.model_var.set("Loading...")
        self._say(f"Switching to {label}.")

        def _reload() -> None:
            try:
                self.server.load_active_model(new_model)
                self._events.put({"type": "model_ready"})
            except Exception as exc:
                self._events.put({"type": "model_error", "message": str(exc)})

        threading.Thread(target=_reload, daemon=True).start()

    def _on_toggle_autotype(self) -> None:
        self.settings.auto_type_enabled = bool(self.auto_type_var.get())
        self._say(
            "Typing at the cursor is on." if self.settings.auto_type_enabled
            else "Typing is paused. Dictation still appears here."
        )

    def _on_toggle_mark_unclear(self) -> None:
        self.settings.mark_unclear = bool(self.mark_unclear_var.get())
        preferences.save(mark_unclear=self.settings.mark_unclear)
        self._say(
            "Unclear words will be marked (Cohere Nano only)." if self.settings.mark_unclear
            else "Unclear words will not be marked."
        )

    def _on_toggle_auto_clean(self) -> None:
        self.settings.auto_clean = bool(self.auto_clean_var.get())
        self._say(f"Grammar fixes are {'on' if self.settings.auto_clean else 'off'}.")
        preferences.save(auto_grammar=self.settings.auto_clean)
        if self.settings.auto_clean and not model_folder(self.settings.models_dir).exists():
            self._offer_grammar_download()
        elif self.settings.auto_clean:
            threading.Thread(target=self.server.load_cleaner, daemon=True).start()

    def _offer_grammar_download(self) -> None:
        """Ask before downloading the grammar model; dictation works without it."""
        if self._downloading_grammar:
            return
        if not messagebox.askyesno(
            "Fix grammar",
            f"Fixing grammar needs a one-time download of a {DOWNLOAD_SIZE} language model "
            "(LFM3 1.7B from Hugging Face). It works best with 16 GB of memory.\n\n"
            "Your notes are never uploaded; the model runs only on this PC. Download it now?\n\n"
            "If you choose No, you can turn on Fix grammar later.",
            parent=self.root,
        ):
            preferences.save(offer_grammar_download=False)
            return
        self._downloading_grammar = True
        self._say(f"Downloading the grammar model ({DOWNLOAD_SIZE}). You can dictate while you wait.")

        def _download() -> None:
            try:
                ensure_model(self.settings.models_dir)
                self.server.load_cleaner()
                self._events.put({"type": "grammar_ready"})
            except Exception as exc:
                self._events.put({"type": "grammar_error", "message": str(exc)})

        threading.Thread(target=_download, daemon=True).start()

    def _append_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def clean_up_note(self) -> None:
        """Offer grammar fixes for everything dictated since the log was last cleared."""
        if not self._note.strip():
            messagebox.showinfo("Clean up note", "Dictate something first, then choose Clean up note.", parent=self.root)
            return
        if not model_folder(self.settings.models_dir).exists() and not messagebox.askyesno(
            "Clean up note",
            f"This needs a one-time download of a {DOWNLOAD_SIZE} language model (LFM3 1.7B from Hugging Face).\n\n"
            "Your notes are never uploaded; the model runs only on this PC. Download it now?",
            parent=self.root,
        ):
            return
        ReviewWindow(
            self.root, self._note, self.settings.models_dir, lambda folder: (
                self.server.cleaner or NoteCleaner.load(folder, self.settings.device)
            )
        )

    def clear_log(self) -> None:
        self._note = ""
        for box in (self.note_box, self.log_box):  # the activity list can quote dictated words
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.configure(state="disabled")
        for tag in self.note_box.tag_names():
            if tag.startswith("said"):
                self.note_box.tag_delete(tag)
        self._show_note()
        self._say("Note cleared from memory.")

    def show_privacy_dialog(self) -> None:
        window = tk.Toplevel(self.root, bg=SHEET)
        window.title("Privacy and licenses")
        theme.place_window(window, 560, 560, 420, 360)
        theme.tint_title_bar(window)
        close = theme.Button(window, "Close", window.destroy, "main")
        close.pack(side="bottom", anchor="e", padx=px(20), pady=px(14))
        window.bind("<Escape>", lambda _e: window.destroy())
        frame, box = theme.scrolling_text(window, theme.ui(10))
        frame.pack(fill="both", expand=True, padx=(px(28), px(6)), pady=(px(16), 0))
        box.tag_configure("title", font=theme.heading(13), spacing1=px(10), spacing3=px(4))
        minutes = self.settings.idle_timeout_sec // 60
        for title, lines in (
            ("Privacy", (
                "Audio and transcription are processed only on this PC.",
                "Your phone and this PC talk over encrypted local Wi-Fi (HTTPS/WSS).",
                "Transcripts stay in memory, are never saved to disk and are gone when you quit.",
                f"The phone disconnects after {minutes} minutes without activity." if minutes
                else "The phone stays connected until you close its page.",
            )),
            ("Medical disclaimer", (
                "MedDictate is an administrative speech-to-text documentation tool and is not a medical device.",
                "Clinicians are solely responsible for reviewing and verifying all dictated text before signing "
                "into the EHR.",
            )),
            ("Open-source licenses", (
                "NVIDIA Parakeet-TDT-0.6B-v2 (CC-BY-4.0, NVIDIA Corporation)",
                "Cohere Transcribe 2 Nano (Apache-2.0, Cohere Labs; ONNX conversion by whisperian and Masterx)",
                "LFM3 1.7B (LFM Open License v1.0, Liquid AI)",
                "onnx-asr, ONNX Runtime, faster-whisper, FastAPI, pystray (MIT / Apache-2.0)",
            )),
        ):
            box.insert("end", title + "\n", "title")
            box.insert("end", "\n".join(lines) + "\n")
        box.configure(state="disabled")
        window.lift()
        close.focus_set()

    def show_window(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def hide_window(self) -> None:
        self.root.withdraw()

    def quit_app(self) -> None:
        if self._tray_icon is not None:
            self._tray_icon.stop()
        if self.on_quit:
            self.on_quit()
        self.root.quit()
        self.root.destroy()

    def _start_tray_icon(self) -> None:
        def _toggle_autotype_tray(_icon, _item) -> None:
            self.settings.auto_type_enabled = not self.settings.auto_type_enabled
            self._events.put({"type": "sync_autotype"})

        def _make_spec_handler(spec_name: str):
            def _handler(_icon, _item) -> None:
                self.settings.specialty = spec_name
                self.server.formatter.set_specialty(spec_name)
                preferences.save(specialty=spec_name)
                self._events.put({"type": "specialty_updated", "specialty": spec_name})
            return _handler

        spec_items = [
            pystray.MenuItem(
                s.capitalize(),
                _make_spec_handler(s),
                checked=lambda _item, name=s: self.settings.specialty == name,
                radio=True,
            )
            for s in SPECIALTY_PROMPTS
        ]

        menu = pystray.Menu(
            pystray.MenuItem("Open MedDictate", lambda _i, _m: self.root.after(0, self.show_window), default=True),
            pystray.MenuItem(
                "Type at the cursor",
                _toggle_autotype_tray,
                checked=lambda _item: self.settings.auto_type_enabled,
            ),
            pystray.MenuItem("Specialty", pystray.Menu(*spec_items)),
            pystray.MenuItem("Clear note", lambda _i, _m: self.root.after(0, self.clear_log)),
            pystray.MenuItem("Privacy and licenses", lambda _i, _m: self.root.after(0, self.show_privacy_dialog)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit MedDictate", lambda _i, _m: self.root.after(0, self.quit_app)),
        )

        self._tray_icon = pystray.Icon(
            "MedDictate",
            _make_tray_icon_image(active=False),
            "MedDictate",
            menu,
        )
        threading.Thread(target=self._tray_icon.run, daemon=True).start()

    def _set_tray_active(self, active: bool) -> None:
        if self._tray_icon is not None:
            self._tray_icon.icon = _make_tray_icon_image(active=active)

    def _poll_events(self) -> None:
        while True:
            try:
                evt = self._events.get_nowait()
            except queue.Empty:
                break

            etype = evt.get("type")
            if etype == "model_ready":
                info = self.server.active_asr_status
                self.model_var.set("Ready")
                self._say(f"Speech model ready: {info['model']} ({info['device']}, {info['compute_type']}).")
                for line in self.server.speed_notes():
                    self._say(line)
                wanted = self.settings.auto_clean and preferences.load().get("offer_grammar_download", True)
                if wanted and not self.start_minimized and not model_folder(self.settings.models_dir).exists():
                    self.root.after(200, self._offer_grammar_download)
            elif etype == "grammar_ready":
                self._downloading_grammar = False
                self._say("Grammar fixes are ready.")
            elif etype == "grammar_error":
                self._downloading_grammar = False
                self._say(f"The grammar model could not be downloaded: {evt['message']}")
            elif etype == "model_error":
                self.model_var.set("Could not load. Choose another model.")
                self._say(f"The speech model could not be loaded: {evt['message']}")
            elif etype == "sync_autotype":
                self.auto_type_var.set(self.settings.auto_type_enabled)
            elif etype == "specialty_updated":
                self.specialty_var.set(evt["specialty"].capitalize())
            elif etype in ("client_connected", "client_disconnected"):
                self._phones = evt["active_clients"]
                self._show_phone_state()
            elif etype == "idle_timeout":
                self._say("The phone was disconnected because it was not being used. Scan the code to reconnect.")
            elif etype == "status":
                if evt["state"] in ("listening", "transcribing"):
                    self._show_status("Listening" if evt["state"] == "listening" else "Transcribing", live=True)
                else:
                    self._show_phone_state()
            elif etype == "correction":
                if evt["ok"]:
                    self._correct_note(evt["old"], evt["word"])
                    self._say(f"Corrected to: {evt['word']}")
                else:
                    self._say(evt["message"])
            elif etype == "ignored":
                self._say(f"Ignored a sound: {evt['reason']}")
            elif etype == "setup_done":
                self._say("Voice setup finished. The noise filter is on.")
            elif etype == "transcript" and evt.get("formatted"):
                self._add_to_note(evt)
                where = "Typed at the cursor" if evt.get("typed") else "Not typed, shown here only"
                self._say(f"{where} ({evt['inference_ms']:.0f} ms).")
                if evt.get("said"):
                    self._append_log(f"    You said: {evt['said']}\n")

        self.root.after(100, self._poll_events)

    def run(self) -> None:
        self._start_tray_icon()
        self._say("Loading the speech model. The first time, it downloads about 300 MB "
                  "and tests whether the processor or the graphics card is faster.")
        if self.start_minimized:
            self.hide_window()

        def _load_model() -> None:
            try:
                self.server.load_active_model()
                self._events.put({"type": "model_ready"})
            except Exception as exc:
                self._events.put({"type": "model_error", "message": str(exc)})

        threading.Thread(target=_load_model, daemon=True).start()
        self.root.after(100, self._poll_events)
        self.root.mainloop()
