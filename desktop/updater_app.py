"""MedDictateUpdater: installs the latest MedDictate release from GitHub (stdlib only).

1. Asks GitHub for the latest release and compares it with the version stamped in MedDictate.exe.
2. Downloads the new file next to the old one and checks its size and SHA-256 against GitHub's.
3. Closes MedDictate (after asking), swaps the file, and puts the old one back if the swap fails.

Inside the project folder it can also rebuild MedDictate.exe from source.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import urllib.error
import urllib.request
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

REPO = "kavinvijay2012/meddictate"
LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
DOWNLOAD_PREFIX = f"https://github.com/{REPO}/releases/download/"
EXE_NAME = "MedDictate.exe"

# Same palette as meddictate/theme.py, repeated because this program must stand alone
CEIL, PALE, INK, INK_SOFT, GREY, SHEET = "#9DABD8", "#E6EAF6", "#18214A", "#2F3A6B", "#5B6488", "#FFFFFF"

Version = tuple[int, int, int]


class UpdateError(Exception):
    """A problem to show to the user as it is written."""


@dataclass(frozen=True)
class Release:
    version: Version
    url: str
    size: int
    sha256: str


def version_text(version: Version) -> str:
    return ".".join(map(str, version))


def parse_release(data: dict) -> Release:
    """Read GitHub's answer. Anything unexpected is refused, never guessed."""
    tag = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", str(data.get("tag_name", "")))
    asset = next((a for a in data.get("assets", []) if a.get("name") == EXE_NAME), None)
    if tag is None or asset is None:
        raise UpdateError("The latest release on GitHub has no MedDictate.exe to install.")
    digest = re.fullmatch(r"sha256:([0-9a-f]{64})", str(asset.get("digest", "")))
    url = str(asset.get("browser_download_url", ""))
    if digest is None or not url.startswith(DOWNLOAD_PREFIX):
        raise UpdateError("GitHub gave no fingerprint for the latest release, so it can't be checked. Nothing was changed.")
    return Release(tuple(map(int, tag.groups())), url, int(asset["size"]), digest[1])


def _open(url: str, timeout: int):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MedDictateUpdater"}), timeout=timeout)


def latest_release() -> Release:
    try:
        with _open(LATEST_URL, 20) as reply:
            data = json.load(reply)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise UpdateError("GitHub is limiting requests from this network. Try again in an hour.") from exc
        raise UpdateError(f"GitHub could not give the latest version (error {exc.code}). Try again later.") from exc
    except (OSError, ValueError) as exc:
        raise UpdateError("GitHub could not be reached. Check the internet connection and try again.") from exc
    return parse_release(data)


def installed_version(exe: Path) -> Version | None:
    """The version stamped in the file, or None for copies older than 0.6.0, which have no stamp."""
    api = ctypes.WinDLL("version")
    size = api.GetFileVersionInfoSizeW(str(exe), None)
    if not size:
        return None
    data = ctypes.create_string_buffer(size)
    block, length = ctypes.c_void_p(), wintypes.UINT()
    if not api.GetFileVersionInfoW(str(exe), 0, size, data):
        return None
    if not api.VerQueryValueW(data, "\\", ctypes.byref(block), ctypes.byref(length)) or length.value < 16:
        return None
    fields = ctypes.cast(block, ctypes.POINTER(wintypes.DWORD * 4))[0]  # signature, struct version, file version
    version = (fields[2] >> 16, fields[2] & 0xFFFF, fields[3] >> 16)
    return version if any(version) else None


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(release: Release, to: Path, progress: Callable[[float], None] = lambda _: None) -> None:
    """Download the release to `to`, which exists afterwards only if it matches GitHub's fingerprint."""
    sha, done = hashlib.sha256(), 0
    try:
        try:
            with _open(release.url, 60) as reply, to.open("wb") as out:
                while chunk := reply.read(262144):
                    out.write(chunk)
                    sha.update(chunk)
                    done += len(chunk)
                    if done > release.size:
                        break
                    progress(100 * done / release.size)
        except PermissionError as exc:
            raise UpdateError(f"This folder can't be changed: {to.parent}. Move MedDictate to another folder.") from exc
        except OSError as exc:
            raise UpdateError("The download stopped before it finished. Nothing was changed. Try again.") from exc
        if done != release.size or sha.hexdigest() != release.sha256:
            raise UpdateError("The download does not match the file on GitHub, so it was deleted. Nothing was changed.")
    except BaseException:
        to.unlink(missing_ok=True)
        raise


def running_copies(exe: Path) -> list[int]:
    """Process ids started from this exact file; copies in other folders are left alone."""
    kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    ids, used = (wintypes.DWORD * 8192)(), wintypes.DWORD()
    psapi.EnumProcesses(ids, ctypes.sizeof(ids), ctypes.byref(used))
    wanted, found = os.path.normcase(exe.resolve()), []
    for pid in ids[: used.value // ctypes.sizeof(wintypes.DWORD)]:
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            continue
        name, length = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
        if kernel.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(length)):
            if os.path.normcase(name.value) == wanted:
                found.append(pid)
        kernel.CloseHandle(handle)
    return found


def close_copies(exe: Path) -> None:
    for pid in running_copies(exe):
        subprocess.run(
            ["taskkill", "/F", "/PID", str(pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )


def _replace(source: Path, target: Path, wait: float) -> None:
    """Rename, waiting while Windows or a virus scanner still holds the file."""
    give_up = time.monotonic() + wait
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if time.monotonic() > give_up:
                raise
            time.sleep(0.25)


def swap(new: Path, exe: Path, wait: float = 10) -> None:
    """Put `new` in place of `exe`, keeping the old file as .bak. On failure the old one is put back."""
    backup = exe.with_name(exe.name + ".bak")
    moved = False
    try:
        if exe.exists():
            _replace(exe, backup, wait)
            moved = True
        _replace(new, exe, wait)
    except OSError as exc:
        if moved:
            _replace(backup, exe, wait)
        raise UpdateError("Windows would not let the file be replaced. Your old version is still in place.") from exc


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


class MedDictateUpdaterGUI:
    def __init__(self) -> None:
        self.base_dir = _app_dir()
        self.target_exe = self.base_dir / EXE_NAME
        self.new_exe = self.base_dir / (EXE_NAME + ".new")
        self.desktop_dir = self.base_dir / "desktop"
        self.build_python = self.desktop_dir / ".venv" / "Scripts" / "python.exe"
        self.release: Release | None = None
        self._calls: queue.Queue[Callable[[], None]] = queue.Queue()

        self.root = tk.Tk()
        self.root.title("MedDictate Updater")
        self.root.geometry("560x340")
        self.root.minsize(520, 320)
        self.root.configure(bg=SHEET)
        self._build_ui()
        self._run_calls()
        self.check()

    @staticmethod
    def _button(parent: tk.Frame, text: str, command: Callable[[], None], main: bool = False) -> tk.Button:
        fill, words = (INK, SHEET) if main else (PALE, INK)
        return tk.Button(
            parent, text=text, command=command, bg=fill, fg=words, activebackground=INK_SOFT if main else CEIL,
            activeforeground=words, disabledforeground=CEIL, relief="flat", bd=0, font=("Segoe UI Semibold", 10),
            padx=14, pady=6, cursor="hand2",
        )

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=CEIL, padx=24, pady=16)
        header.pack(fill="x")
        self.title_var = tk.StringVar()
        tk.Label(header, textvariable=self.title_var, font=("Segoe UI Semibold", 16), fg=INK, bg=CEIL).pack(anchor="w")
        tk.Label(
            header, text=str(self.target_exe), font=("Segoe UI", 9), fg=INK_SOFT, bg=CEIL, wraplength=500, justify="left",
        ).pack(anchor="w")

        footer = tk.Frame(self.root, bg=SHEET, padx=24)
        footer.pack(side="bottom", fill="x", pady=(6, 18))
        self.main_btn = self._button(footer, "Check again", self.check, main=True)
        self.main_btn.pack(side="left")
        self.open_btn = self._button(footer, "Open MedDictate", self._launch_meddictate)
        self.open_btn.pack(side="left", padx=8)
        self.rebuild_btn = None
        if (self.desktop_dir / "build_exe.py").exists() and self.build_python.exists():
            self.rebuild_btn = self._button(footer, "Rebuild from source", self._start_rebuild)
            self.rebuild_btn.pack(side="right")

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Horizontal.TProgressbar", troughcolor=PALE, background=INK, bordercolor=PALE, lightcolor=INK, darkcolor=INK,
        )
        body = tk.Frame(self.root, bg=SHEET, padx=24, pady=18)
        body.pack(fill="both", expand=True)
        self.message_var = tk.StringVar()
        tk.Label(
            body, textvariable=self.message_var, font=("Segoe UI", 11), fg=INK, bg=SHEET, wraplength=500, justify="left",
            anchor="w",
        ).pack(fill="x")
        self.progress = ttk.Progressbar(body, mode="determinate")

    # Tkinter may only be touched from its own thread, so workers queue their calls
    def _run_calls(self) -> None:
        while not self._calls.empty():
            self._calls.get_nowait()()
        self.root.after(50, self._run_calls)

    def _in_background(self, work: Callable[[], object], then: Callable[[object], None]) -> None:
        def _run() -> None:
            try:
                result = work()
            except UpdateError as exc:
                self._calls.put(lambda text=str(exc): self._failed(text))
            except Exception as exc:
                self._calls.put(lambda text=f"Something went wrong: {exc}": self._failed(text))
            else:
                self._calls.put(lambda: then(result))

        threading.Thread(target=_run, daemon=True).start()

    def _show(self, title: str, message: str, busy: bool = False, moving: str = "") -> None:
        self.title_var.set(title)
        self.message_var.set(message)
        for button in filter(None, (self.main_btn, self.open_btn, self.rebuild_btn)):
            button.configure(state="disabled" if busy else "normal")
        if not self.target_exe.exists():
            self.open_btn.configure(state="disabled")
        self.progress.stop()
        self.progress.pack_forget()
        if moving:
            self.progress.configure(mode=moving, value=0)
            self.progress.pack(fill="x", pady=(16, 0))
            if moving == "indeterminate":
                self.progress.start(12)

    def _offer(self, text: str, command: Callable[[], None]) -> None:
        self.main_btn.configure(text=text, command=command)

    def _failed(self, message: str) -> None:
        self._show("Not updated", message)
        self._offer("Try again", self.check)

    def check(self) -> None:
        self._show("Checking for updates", "Asking GitHub for the latest version.", busy=True)

        def _look() -> tuple[Release, Version | None, bool]:
            release = latest_release()
            if not self.target_exe.exists():
                return release, None, False
            return release, installed_version(self.target_exe), file_sha256(self.target_exe) == release.sha256

        self._in_background(_look, lambda found: self._checked(*found))

    def _checked(self, release: Release, installed: Version | None, same_file: bool) -> None:
        self.release = release
        latest = version_text(release.version)
        megabytes = f"{release.size / 1024 / 1024:.0f} MB"
        if not self.target_exe.exists():
            self._show(f"Install MedDictate {latest}", f"MedDictate is not in this folder yet. The download is {megabytes}.")
            self._offer("Install", self._start_update)
        elif same_file or installed == release.version:
            self._show("MedDictate is up to date", f"You have version {latest}, the latest.")
            self._offer("Check again", self.check)
        elif installed is not None and installed > release.version:
            self._show(
                "MedDictate is up to date",
                f"You have version {version_text(installed)}, which is newer than the latest release ({latest}).",
            )
            self._offer("Check again", self.check)
        else:
            have = f"version {version_text(installed)}" if installed else "an older version"
            self._show(f"MedDictate {latest} is available", f"You have {have}. The download is {megabytes}.")
            self._offer("Update", self._start_update)

    def _start_update(self) -> None:
        release = self.release
        self._show("Downloading", "MedDictate keeps working while this downloads.", busy=True, moving="determinate")
        self._in_background(
            lambda: download(
                release, self.new_exe, lambda pct: self._calls.put(lambda: self.progress.configure(value=pct))
            ),
            lambda _: self._install(f"MedDictate {version_text(release.version)} is installed"),
        )

    def _install(self, done_title: str) -> None:
        """Swap in the checked file, asking first if MedDictate is open."""
        if running_copies(self.target_exe) and not messagebox.askokcancel(
            "Close MedDictate?",
            "MedDictate is open. Installing closes it, disconnects the phone and clears the note in its window.\n\n"
            "Copy anything you still need first, then choose OK.",
            parent=self.root,
        ):
            self.new_exe.unlink(missing_ok=True)
            self._failed("You chose not to close MedDictate. Nothing was changed.")
            return
        self._show("Installing", "Replacing MedDictate.", busy=True, moving="indeterminate")

        def _swap() -> None:
            close_copies(self.target_exe)
            try:
                swap(self.new_exe, self.target_exe)
            finally:
                self.new_exe.unlink(missing_ok=True)

        def _finished(_: object) -> None:
            backup = self.target_exe.with_name(EXE_NAME + ".bak")
            kept = f"The previous version is kept as {backup.name}." if backup.exists() else ""
            self._show(done_title, kept)
            self._offer("Check again", self.check)

        self._in_background(_swap, _finished)

    def _start_rebuild(self) -> None:
        self._show("Building from source", "This takes a minute or two.", busy=True, moving="indeterminate")

        def _build() -> None:
            with tempfile.TemporaryDirectory(prefix="meddictate_out_") as out:
                result = subprocess.run(
                    [str(self.build_python), "build_exe.py", "app", "--out", out], cwd=self.desktop_dir,
                    capture_output=True, text=True, errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
                )
                if result.returncode:
                    raise UpdateError(f"The build failed. Nothing was changed.\n\n{(result.stderr or result.stdout)[-400:]}")
                shutil.move(Path(out) / EXE_NAME, self.new_exe)

        self._in_background(_build, lambda _: self._install("MedDictate was rebuilt"))

    def _launch_meddictate(self) -> None:
        os.startfile(self.target_exe)

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    MedDictateUpdaterGUI().run()
