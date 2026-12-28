"""Build MedDictate.exe or MedDictateUpdater.exe, stamped with the app's version.

    .venv/Scripts/python.exe build_exe.py app --out <folder>
    .venv/Scripts/python.exe build_exe.py updater --out <folder>

The version stamp is how the updater knows which version is installed.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_FLAGS = [
    *(f"--collect-all={name}" for name in (
        "onnx_asr", "onnxruntime", "onnxruntime_ep_webgpu", "faster_whisper", "ctranslate2", "pystray", "sherpa_onnx",
    )),
    *(f"--hidden-import={name}" for name in (
        "uvicorn.logging", "uvicorn.loops", "uvicorn.loops.auto", "uvicorn.protocols", "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto", "uvicorn.protocols.websockets", "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan", "uvicorn.lifespan.on", "websockets.legacy", "websockets.legacy.server",
        "PIL._tkinter_finder",
    )),
    f"--paths={HERE / 'src'}",
]
TARGETS = {
    "app": ("MedDictate", "launcher.py", APP_FLAGS),
    "updater": ("MedDictateUpdater", "updater_app.py", []),
}


def app_version() -> str:
    source = (HERE / "src" / "meddictate" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__ = "(\d+\.\d+\.\d+)"', source)[1]


def version_resource(name: str, version: str) -> str:
    numbers = (*map(int, version.split(".")), 0)
    strings = {"ProductName": name, "FileDescription": name, "FileVersion": version, "ProductVersion": version}
    table = ", ".join(f"StringStruct({k!r}, {v!r})" for k, v in strings.items())
    return (
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, mask=0x3f, flags=0x0, OS=0x40004, "
        "fileType=0x1, subtype=0x0, date=(0, 0)), kids=["
        f"StringFileInfo([StringTable('040904B0', [{table}])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])])"
    )


def build(target: str, out: Path) -> Path:
    name, script, flags = TARGETS[target]
    with tempfile.TemporaryDirectory(prefix="meddictate_build_") as work:
        stamp = Path(work) / "version.txt"
        stamp.write_text(version_resource(name, app_version()), encoding="utf-8")
        subprocess.run(
            [
                sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed",
                f"--name={name}", f"--distpath={out}", f"--workpath={work}", f"--specpath={work}",
                f"--version-file={stamp}", *flags, str(HERE / script),
            ],
            check=True,
        )
    return out / f"{name}.exe"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(build(args.target, args.out.resolve()))
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
