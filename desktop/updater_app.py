"""MedDictateUpdater — Standalone Windows GUI Updater & Rebuilder (.exe).

Supports two workflows from one tiny executable (stdlib-only, no dependencies):
1. Download Update from URL: downloads a new MedDictate.exe, backs up the old
   executable, swaps it in place, and lets you launch MedDictate in 1 click.
2. Rebuild from Local Source: if run inside the MedDictate project folder,
   rebuilds the single-file MedDictate.exe with PyInstaller (replaces rebuild_exe.bat).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import urllib.request
from pathlib import Path
from tkinter import messagebox, ttk


DEFAULT_RELEASE_URL = (
    "https://github.com/kavinvijay2012/meddictate/releases/latest/download/MedDictate.exe"
)


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


class MedDictateUpdaterGUI:
    def __init__(self) -> None:
        self.base_dir = _app_dir()
        self.target_exe = self.base_dir / "MedDictate.exe"
        self.desktop_dir = self.base_dir / "desktop"
        self.pyinstaller = self.desktop_dir / ".venv" / "Scripts" / "pyinstaller.exe"

        self.root = tk.Tk()
        self.root.title("MedDictate Updater")
        self.root.geometry("560x440")
        self.root.minsize(500, 400)
        self.root.configure(bg="#0f172a")
        self._busy = False
        self._build_ui()

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#0f172a", padx=16, pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text="MedDictate Updater",
            font=("Segoe UI", 15, "bold"),
            fg="#f8fafc",
            bg="#0f172a",
        ).pack(anchor="w")
        tk.Label(
            header,
            text=f"Target: {self.target_exe}",
            font=("Consolas", 8),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack(anchor="w", pady=(2, 0))

        # URL Download Card
        url_card = tk.Frame(self.root, bg="#1e293b", padx=14, pady=12)
        url_card.pack(fill="x", padx=16, pady=(0, 10))
        tk.Label(
            url_card,
            text="Download Updated MedDictate.exe from URL",
            font=("Segoe UI", 10, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
        ).pack(anchor="w")

        self.url_var = tk.StringVar(value=DEFAULT_RELEASE_URL)
        url_entry = tk.Entry(
            url_card,
            textvariable=self.url_var,
            bg="#0b1220",
            fg="#f8fafc",
            insertbackground="#f8fafc",
            relief="flat",
            font=("Consolas", 9),
        )
        url_entry.pack(fill="x", pady=(6, 8), ipady=5)

        btn_row = tk.Frame(url_card, bg="#1e293b")
        btn_row.pack(fill="x")
        self.download_btn = tk.Button(
            btn_row,
            text="Download & Install Update",
            command=self._start_download,
            bg="#0ea5e9",
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
        )
        self.download_btn.pack(side="left")

        if self.pyinstaller.exists():
            self.rebuild_btn = tk.Button(
                btn_row,
                text="Rebuild MedDictate.exe from Source",
                command=self._start_rebuild,
                bg="#22c55e",
                fg="#052e16",
                relief="flat",
                font=("Segoe UI", 9, "bold"),
                padx=12,
                pady=6,
            )
            self.rebuild_btn.pack(side="right")
        else:
            self.rebuild_btn = None

        # Progress bar
        self.progress = ttk.Progressbar(self.root, mode="determinate")
        self.progress.pack(fill="x", padx=16, pady=(0, 8))

        # Footer (pinned at bottom before log box)
        footer = tk.Frame(self.root, bg="#0f172a", padx=16)
        footer.pack(side="bottom", fill="x", pady=(6, 12))
        self.launch_btn = tk.Button(
            footer,
            text="Launch MedDictate.exe",
            command=self._launch_meddictate,
            bg="#0ea5e9",
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
        )
        self.launch_btn.pack(side="left")
        tk.Button(
            footer,
            text="Close",
            command=self.root.destroy,
            bg="#334155",
            fg="#f8fafc",
            relief="flat",
            font=("Segoe UI", 9),
            padx=14,
            pady=6,
        ).pack(side="right")

        # Log output
        self.log_box = tk.Text(
            self.root,
            bg="#0b1220",
            fg="#cbd5e1",
            font=("Consolas", 9),
            wrap="word",
            relief="flat",
            height=9,
            padx=10,
            pady=8,
        )
        self.log_box.pack(fill="both", expand=True, padx=16, pady=(0, 6))
        self._log("Ready. Paste a release URL to download an update" + (
            ", or click 'Rebuild MedDictate.exe from Source'." if self.rebuild_btn else "."
        ))

    def _log(self, msg: str) -> None:
        def _append() -> None:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.root.after(0, _append)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.root.after(0, lambda: self.download_btn.configure(state=state))
        if self.rebuild_btn is not None:
            self.root.after(0, lambda: self.rebuild_btn.configure(state=state))

    @staticmethod
    def _stop_running_meddictate() -> None:
        subprocess.run(
            ["taskkill", "/F", "/IM", "MedDictate.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def _start_download(self) -> None:
        url = self.url_var.get().strip()
        if not url.startswith(("http://", "https://")):
            messagebox.showwarning("Invalid URL", "Please enter a valid http:// or https:// download URL.", parent=self.root)
            return
        self._set_busy(True)
        self.progress.configure(mode="determinate", value=0)
        threading.Thread(target=self._download_worker, args=(url,), daemon=True).start()

    def _download_worker(self, url: str) -> None:
        tmp_path = self.base_dir / "MedDictate.exe.new"
        bak_path = self.base_dir / "MedDictate.exe.bak"
        try:
            self._log(f"Downloading update from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "MedDictateUpdater/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = min(100.0, (downloaded / total) * 100.0)
                            self.root.after(0, lambda p=pct: self.progress.configure(value=p))

            self._log(f"Downloaded {downloaded / (1024 * 1024):.1f} MB. Replacing MedDictate.exe...")
            self._stop_running_meddictate()
            if self.target_exe.exists():
                shutil.copy2(self.target_exe, bak_path)
            shutil.move(str(tmp_path), str(self.target_exe))
            self._log("Update installed successfully! Click 'Launch MedDictate.exe' to start.")
        except Exception as exc:
            self._log(f"[ERROR] Update failed: {exc}")
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        finally:
            self._set_busy(False)

    def _start_rebuild(self) -> None:
        self._set_busy(True)
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        threading.Thread(target=self._rebuild_worker, daemon=True).start()

    def _rebuild_worker(self) -> None:
        work_tmp = self.base_dir / "build_onefile_tmp"
        try:
            self._log("Stopping any running MedDictate.exe...")
            self._stop_running_meddictate()
            self._log("Running PyInstaller --onefile build (takes ~1-2 minutes)...")
            cmd = [
                str(self.pyinstaller),
                "--noconfirm",
                "--clean",
                "--onefile",
                "--windowed",
                "--name",
                "MedDictate",
                "--distpath",
                str(self.base_dir),
                "--workpath",
                str(work_tmp),
                "--collect-all",
                "onnx_asr",
                "--collect-all",
                "onnxruntime",
                "--collect-all",
                "faster_whisper",
                "--collect-all",
                "ctranslate2",
                "--collect-all",
                "pystray",
                "--collect-all",
                "sherpa_onnx",
                "--hidden-import",
                "uvicorn.logging",
                "--hidden-import",
                "uvicorn.loops",
                "--hidden-import",
                "uvicorn.loops.auto",
                "--hidden-import",
                "uvicorn.protocols",
                "--hidden-import",
                "uvicorn.protocols.http",
                "--hidden-import",
                "uvicorn.protocols.http.auto",
                "--hidden-import",
                "uvicorn.protocols.websockets",
                "--hidden-import",
                "uvicorn.protocols.websockets.auto",
                "--hidden-import",
                "uvicorn.lifespan",
                "--hidden-import",
                "uvicorn.lifespan.on",
                "--hidden-import",
                "websockets.legacy",
                "--hidden-import",
                "websockets.legacy.server",
                "--hidden-import",
                "PIL._tkinter_finder",
                "launcher.py",
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(self.desktop_dir),
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "")[-800:]
                self._log(f"[ERROR] Build failed (exit {proc.returncode}):\n{tail}")
            else:
                shutil.rmtree(work_tmp, ignore_errors=True)
                size_mb = self.target_exe.stat().st_size / (1024 * 1024)
                self._log(f"Build complete! Updated {self.target_exe.name} ({size_mb:.1f} MB).")
        except Exception as exc:
            self._log(f"[ERROR] Rebuild exception: {exc}")
        finally:
            self.root.after(0, self.progress.stop)
            self.root.after(0, lambda: self.progress.configure(mode="determinate", value=100))
            self._set_busy(False)

    def _launch_meddictate(self) -> None:
        if not self.target_exe.exists():
            messagebox.showerror("Not Found", f"{self.target_exe} does not exist yet.", parent=self.root)
            return
        os.startfile(str(self.target_exe))

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    MedDictateUpdaterGUI().run()
