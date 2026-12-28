"""Windows background system tray app + collapsible QR/Status window.

Runs quietly in the Windows taskbar system tray. Closing the window hides it
back to the tray so dictation keeps working in the background. Right-click the
tray icon to show the QR code, toggle auto-typing, switch specialty, or quit.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

import pystray
from PIL import Image, ImageDraw, ImageTk

from . import preferences
from .config import AVAILABLE_MODELS, SPECIALTY_PROMPTS, Settings
from .note_cleanup import DOWNLOAD_SIZE, NoteCleaner, ensure_model, model_folder
from .pairing import PairingSession
from .review_window import ReviewWindow
from .server import DictationServer


def _make_tray_icon_image(active: bool = False) -> Image.Image:
    """Draw a crisp 64x64 medical microphone tray icon."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = (239, 68, 68, 255) if active else (14, 165, 233, 255)
    draw.ellipse((4, 4, 60, 60), fill=bg)
    # Simple white microphone capsule
    draw.rounded_rectangle((24, 15, 40, 38), radius=8, fill=(255, 255, 255, 255))
    draw.arc((18, 22, 46, 46), start=0, end=180, fill=(255, 255, 255, 255), width=4)
    draw.line((32, 46, 32, 53), fill=(255, 255, 255, 255), width=4)
    draw.line((23, 53, 41, 53), fill=(255, 255, 255, 255), width=4)
    return img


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

        self.root = tk.Tk()
        self.root.title("MedDictate — Background Medical Dictation")
        self.root.geometry("760x600")
        self.root.minsize(520, 520)
        self.root.configure(bg="#0f172a")
        # Closing the window minimizes to the system tray instead of exiting
        self.root.protocol("WM_DELETE_WINDOW", self.hide_window)
        self._build_ui()

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")

        header = tk.Frame(self.root, bg="#0f172a", pady=12, padx=16)
        header.pack(fill="x")
        tk.Label(
            header,
            text="MedDictate (Running in Background)",
            font=("Segoe UI", 15, "bold"),
            fg="#f8fafc",
            bg="#0f172a",
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Close this window anytime — MedDictate stays active in your Windows system tray.",
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack(anchor="w")

        # QR Pairing Card
        qr_card = tk.Frame(self.root, bg="#1e293b", padx=16, pady=12)
        qr_card.pack(fill="x", padx=16, pady=6)

        self.qr_label = tk.Label(qr_card, bg="white")
        self.qr_label.pack(side="left", padx=(0, 16))
        self._refresh_qr()

        info_col = tk.Frame(qr_card, bg="#1e293b")
        info_col.pack(side="left", fill="both", expand=True)

        self.qr_title_var = tk.StringVar(value="Scan with iPhone Camera")
        tk.Label(
            info_col,
            textvariable=self.qr_title_var,
            font=("Segoe UI", 11, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
        ).pack(anchor="w")

        tk.Label(
            info_col,
            text=f"Phone URL:\n{self.pairing.http_scheme}://{self.pairing.host}:{self.pairing.port}/phone",
            font=("Consolas", 8),
            fg="#38bdf8",
            bg="#1e293b",
            justify="left",
            wraplength=245,
        ).pack(anchor="w", pady=(4, 4))

        self.qr_mode_btn = tk.Button(
            info_col,
            text="Switch to Native iOS App QR",
            command=self._toggle_qr_mode,
            bg="#334155",
            fg="#f8fafc",
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=3,
        )
        self.qr_mode_btn.pack(anchor="w", pady=(2, 6))

        self.status_var = tk.StringVar(value="Waiting for iPhone connection...")
        tk.Label(
            info_col,
            textvariable=self.status_var,
            font=("Segoe UI", 9, "bold"),
            fg="#fbbf24",
            bg="#1e293b",
            wraplength=240,
            justify="left",
        ).pack(anchor="w")

        self.model_var = tk.StringVar(value=f"Model: {self.settings.model_name_or_path} (loading...)")
        tk.Label(
            info_col,
            textvariable=self.model_var,
            font=("Segoe UI", 9),
            fg="#cbd5e1",
            bg="#1e293b",
            wraplength=240,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        # Controls Row
        controls = tk.Frame(self.root, bg="#0f172a", padx=16, pady=6)
        controls.pack(fill="x")

        tk.Label(controls, text="Specialty:", fg="#cbd5e1", bg="#0f172a", font=("Segoe UI", 9)).pack(
            side="left"
        )
        self.specialty_var = tk.StringVar(value=self.settings.specialty)
        spec_menu = ttk.Combobox(
            controls,
            textvariable=self.specialty_var,
            values=list(SPECIALTY_PROMPTS.keys()),
            state="readonly",
            width=12,
        )
        spec_menu.pack(side="left", padx=(4, 12))
        spec_menu.bind("<<ComboboxSelected>>", self._on_specialty_change)

        tk.Label(controls, text="Model:", fg="#cbd5e1", bg="#0f172a", font=("Segoe UI", 9)).pack(
            side="left"
        )
        model_choices = list(dict.fromkeys([self.settings.model_name_or_path, *AVAILABLE_MODELS]))
        self.model_choice_var = tk.StringVar(value=self.settings.model_name_or_path)
        model_menu = ttk.Combobox(
            controls,
            textvariable=self.model_choice_var,
            values=model_choices,
            state="readonly",
            width=13,
        )
        model_menu.pack(side="left", padx=(4, 12))
        model_menu.bind("<<ComboboxSelected>>", self._on_model_change)

        self.auto_type_var = tk.BooleanVar(value=self.settings.auto_type_enabled)
        tk.Checkbutton(
            controls,
            text="Auto-Type",
            variable=self.auto_type_var,
            command=self._on_toggle_autotype,
            fg="#f8fafc",
            bg="#0f172a",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            activeforeground="#f8fafc",
            font=("Segoe UI", 9),
        ).pack(side="left")

        self.mark_unclear_var = tk.BooleanVar(value=self.settings.mark_unclear)
        tk.Checkbutton(
            controls,
            text="Mark unclear",
            variable=self.mark_unclear_var,
            command=self._on_toggle_mark_unclear,
            fg="#f8fafc",
            bg="#0f172a",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            activeforeground="#f8fafc",
            font=("Segoe UI", 9),
        ).pack(side="left")

        self.auto_clean_var = tk.BooleanVar(value=self.settings.auto_clean)
        tk.Checkbutton(
            controls,
            text="Auto grammar",
            variable=self.auto_clean_var,
            command=self._on_toggle_auto_clean,
            fg="#f8fafc",
            bg="#0f172a",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            activeforeground="#f8fafc",
            font=("Segoe UI", 9),
        ).pack(side="left")

        # Footer buttons (packed with side="bottom" BEFORE log_box so they are never clipped)
        footer = tk.Frame(self.root, bg="#0f172a", padx=16)
        footer.pack(side="bottom", fill="x", pady=(6, 12))
        tk.Button(
            footer,
            text="Minimize to Tray",
            command=self.hide_window,
            bg="#0ea5e9",
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
        ).pack(side="left")
        tk.Button(
            footer,
            text="Clean up note",
            command=self.clean_up_note,
            bg="#1e293b",
            fg="#cbd5e1",
            relief="flat",
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
        ).pack(side="left", padx=(8, 0))
        tk.Button(
            footer,
            text="Clear Log",
            command=self.clear_log,
            bg="#1e293b",
            fg="#cbd5e1",
            relief="flat",
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
        ).pack(side="left", padx=(8, 0))
        tk.Button(
            footer,
            text="Privacy & Licenses",
            command=self.show_privacy_dialog,
            bg="#1e293b",
            fg="#cbd5e1",
            relief="flat",
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
        ).pack(side="left", padx=(8, 0))
        tk.Button(
            footer,
            text="Quit",
            command=self.quit_app,
            bg="#334155",
            fg="#f8fafc",
            relief="flat",
            font=("Segoe UI", 9),
            padx=12,
            pady=6,
        ).pack(side="right")

        # Live Transcript Log
        tk.Label(
            self.root,
            text="Live Continuous Dictation Log",
            font=("Segoe UI", 10, "bold"),
            fg="#cbd5e1",
            bg="#0f172a",
            padx=16,
        ).pack(anchor="w", pady=(6, 2))

        self.log_box = tk.Text(
            self.root,
            bg="#0b1220",
            fg="#e2e8f0",
            font=("Segoe UI", 10),
            wrap="word",
            relief="flat",
            height=8,
            padx=12,
            pady=10,
        )
        self.log_box.pack(fill="both", expand=True, padx=16, pady=(0, 6))
        self.log_box.insert(
            "end",
            "1. Scan the QR code with your iPhone Camera (tap 'Show Details -> Visit' once for local HTTPS).\n"
            "2. Tap START LIVE once on your iPhone.\n"
            "3. Click into any Windows app (Epic, Word, Notepad, browser) and talk naturally — it types live as you speak!\n\n",
        )
        self.log_box.configure(state="disabled")

    def _refresh_qr(self) -> None:
        qr_img = self.pairing.to_pil_image(box_size=5, for_camera=self._qr_for_camera)
        self._qr_photo = ImageTk.PhotoImage(qr_img)
        self.qr_label.configure(image=self._qr_photo)

    def _toggle_qr_mode(self) -> None:
        self._qr_for_camera = not self._qr_for_camera
        self._refresh_qr()
        if self._qr_for_camera:
            self.qr_title_var.set("Scan with iPhone Camera")
            self.qr_mode_btn.configure(text="Switch to Native iOS App QR")
        else:
            self.qr_title_var.set("Scan with MedDictate iOS App")
            self.qr_mode_btn.configure(text="Switch to iPhone Camera QR")

    def _on_specialty_change(self, _event=None) -> None:
        self.settings.specialty = self.specialty_var.get()
        self.server.formatter.set_specialty(self.settings.specialty)
        preferences.save(specialty=self.settings.specialty)
        self._append_log(f"[Specialty switched to {self.settings.specialty}]\n")

    def _on_model_change(self, _event=None) -> None:
        new_model = self.model_choice_var.get()
        self.settings.model_name_or_path = new_model
        preferences.save(model=new_model)
        self.model_var.set(f"Model: {new_model} (loading...)")
        self._append_log(f"[Switching local AI model to {new_model}...]\n")

        def _reload() -> None:
            try:
                self.server.load_active_model(new_model)
                self._events.put({"type": "model_ready"})
            except Exception as exc:
                self._events.put({"type": "model_error", "message": str(exc)})

        threading.Thread(target=_reload, daemon=True).start()

    def _on_toggle_autotype(self) -> None:
        self.settings.auto_type_enabled = bool(self.auto_type_var.get())
        state = "enabled" if self.settings.auto_type_enabled else "paused"
        self._append_log(f"[Cursor auto-typing {state}]\n")

    def _on_toggle_mark_unclear(self) -> None:
        self.settings.mark_unclear = bool(self.mark_unclear_var.get())
        preferences.save(mark_unclear=self.settings.mark_unclear)
        state = "on (Cohere model only)" if self.settings.mark_unclear else "off"
        self._append_log(f"[Marking unclear words: {state}]\n")

    def _on_toggle_auto_clean(self) -> None:
        self.settings.auto_clean = bool(self.auto_clean_var.get())
        preferences.save(auto_grammar=self.settings.auto_clean)
        if self.settings.auto_clean and not model_folder(self.settings.models_dir).exists():
            self._offer_grammar_download()
        elif self.settings.auto_clean:
            threading.Thread(target=self.server.load_cleaner, daemon=True).start()
        self._append_log(f"[Auto grammar: {'on' if self.settings.auto_clean else 'off'}]\n")

    def _offer_grammar_download(self) -> None:
        """Ask before downloading the grammar model; dictation works without it."""
        if self._downloading_grammar:
            return
        if not messagebox.askyesno(
            "Automatic grammar",
            f"Automatic grammar needs a one-time download of a {DOWNLOAD_SIZE} language model "
            "(LFM3 1.7B from Hugging Face). It works best with 16 GB of memory.\n\n"
            "Your notes are never uploaded; the model runs only on this PC. Download it now?\n\n"
            "You can turn on Auto grammar later if you choose No.",
            parent=self.root,
        ):
            preferences.save(offer_grammar_download=False)
            return
        self._downloading_grammar = True
        self._append_log(f"[Downloading the grammar model ({DOWNLOAD_SIZE}). You can dictate while you wait.]\n")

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
            self.root, self._note, self.settings.models_dir, lambda folder: self.server.cleaner or NoteCleaner(folder)
        )

    def clear_log(self) -> None:
        self._note = ""
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.insert("end", "[Transcript log cleared from memory]\n")
        self.log_box.configure(state="disabled")

    def show_privacy_dialog(self) -> None:
        messagebox.showinfo(
            "MedDictate — Privacy, Disclaimer & Licenses",
            "PRIVACY & ZERO-PHI ARCHITECTURE\n"
            "• 100% local processing: audio and AI transcription run strictly on this PC.\n"
            "• Encrypted local Wi-Fi (HTTPS/WSS) between your phone and this PC.\n"
            "• Zero disk storage: transcripts stay in memory only and clear on exit.\n"
            "• Idle auto-disconnect: paired phone disconnects automatically after "
            f"{self.settings.idle_timeout_sec // 60} min of inactivity.\n\n"
            "MEDICAL DISCLAIMER\n"
            "• MedDictate is an administrative speech-to-text documentation tool and is NOT a medical device.\n"
            "• Clinicians are solely responsible for reviewing and verifying all dictated text before signing into the EHR.\n\n"
            "OPEN-SOURCE ATTRIBUTION\n"
            "• NVIDIA Parakeet-TDT-0.6B-v2 (CC-BY-4.0, NVIDIA Corporation)\n"
            "• Cohere Transcribe 2 Nano (Apache-2.0, Cohere Labs; ONNX conversion by whisperian and Masterx)\n"
            "• LFM3 1.7B (LFM Open License v1.0, Liquid AI)\n"
            "• onnx-asr, ONNX Runtime, faster-whisper, FastAPI, pystray (MIT / Apache-2.0)",
            parent=self.root,
        )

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
            pystray.MenuItem("Show QR & Status", lambda _i, _m: self.root.after(0, self.show_window), default=True),
            pystray.MenuItem(
                "Auto-Type at Cursor",
                _toggle_autotype_tray,
                checked=lambda _item: self.settings.auto_type_enabled,
            ),
            pystray.MenuItem("Specialty", pystray.Menu(*spec_items)),
            pystray.MenuItem("Clear Transcript Log", lambda _i, _m: self.root.after(0, self.clear_log)),
            pystray.MenuItem("Privacy & Licenses", lambda _i, _m: self.root.after(0, self.show_privacy_dialog)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit MedDictate", lambda _i, _m: self.root.after(0, self.quit_app)),
        )

        self._tray_icon = pystray.Icon(
            "MedDictate",
            _make_tray_icon_image(active=False),
            "MedDictate — Local Medical AI Dictation",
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
                self.model_var.set(f"Model: {info['model']} ({info['device']}/{info['compute_type']})")
                wanted = self.settings.auto_clean and preferences.load().get("offer_grammar_download", True)
                if wanted and not self.start_minimized and not model_folder(self.settings.models_dir).exists():
                    self.root.after(200, self._offer_grammar_download)
            elif etype == "grammar_ready":
                self._downloading_grammar = False
                self._append_log("[Automatic grammar is ready]\n")
            elif etype == "grammar_error":
                self._downloading_grammar = False
                self._append_log(f"[The grammar model could not be downloaded: {evt['message']}]\n")
            elif etype == "model_error":
                self.model_var.set("Model load failed (see log)")
                self._append_log(f"[ERROR] Failed to load ASR model: {evt['message']}\n")
            elif etype == "sync_autotype":
                self.auto_type_var.set(self.settings.auto_type_enabled)
            elif etype == "specialty_updated":
                self.specialty_var.set(evt["specialty"])
            elif etype == "client_connected":
                self.status_var.set(f"iPhone connected ({evt['active_clients']} active)")
            elif etype == "client_disconnected":
                if evt["active_clients"] == 0:
                    self.status_var.set("Waiting for iPhone connection...")
                    self._set_tray_active(False)
            elif etype == "idle_timeout":
                self.status_var.set("Disconnected (idle timeout)")
                self._set_tray_active(False)
                self._append_log("[Session auto-disconnected after inactivity for security]\n")
            elif etype == "status":
                state = evt["state"]
                self.status_var.set(f"Status: {state.capitalize()}")
                self._set_tray_active(state in ("listening", "transcribing"))
            elif etype == "correction":
                if evt["ok"]:
                    before, found, after = self._note.rpartition(evt["old"])
                    if found:
                        self._note = before + evt["word"] + after
                    self._append_log(f"[Corrected to: {evt['word']}]\n")
                else:
                    self._append_log(f"[{evt['message']}]\n")
            elif etype == "ignored":
                self._append_log(f"[Ignored a sound: {evt['reason']}]\n")
            elif etype == "setup_done":
                self._append_log("[Voice setup finished: background filter is on]\n")
            elif etype == "transcript" and evt.get("formatted"):
                tag = "TYPED" if evt.get("typed") else "LOGGED"
                self._append_log(f"[{tag} • {evt['inference_ms']}ms] {evt['formatted']}\n")
                if evt.get("said"):
                    self._append_log(f"    (you said: {evt['said']})\n")
                self._note += evt["formatted"] + ("" if evt["formatted"].endswith("\n") else " ")

        self.root.after(100, self._poll_events)

    def run(self) -> None:
        self._start_tray_icon()
        self._append_log("[Loading the speech model. The first time, it downloads about 300 MB.]\n")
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
