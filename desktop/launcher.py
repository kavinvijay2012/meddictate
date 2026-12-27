"""Standalone PyInstaller entrypoint for MedDictate.exe."""

import multiprocessing
import os
import sys


def _main() -> None:
    multiprocessing.freeze_support()
    # PyInstaller --windowed sets stdout/stderr to None, which breaks uvicorn's
    # default TTY check unless redirected to os.devnull.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    from meddictate.cli import main

    main()


if __name__ == "__main__":
    _main()
