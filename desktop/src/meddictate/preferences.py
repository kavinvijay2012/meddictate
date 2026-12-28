"""Remember the choices made in the window (never anything dictated)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from .config import AVAILABLE_MODELS, SPECIALTY_PROMPTS

logger = logging.getLogger(__name__)

# name -> is this saved value still valid?
_ALLOWED = {
    "model": lambda v: v in AVAILABLE_MODELS,
    "specialty": lambda v: v in SPECIALTY_PROMPTS,
    "auto_grammar": lambda v: isinstance(v, bool),
    "mark_unclear": lambda v: isinstance(v, bool),
    "offer_grammar_download": lambda v: isinstance(v, bool),
}


def _path() -> Path:
    return Path(os.environ.get("MEDDICTATE_SETTINGS") or Path.home() / ".meddictate" / "settings.json")


def load() -> dict:
    try:
        saved = json.loads(_path().read_text(encoding="utf-8"))
        return {k: v for k, v in saved.items() if k in _ALLOWED and _ALLOWED[k](v)}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError, TypeError):
        logger.warning("Saved settings could not be read; using the defaults")
        return {}


def save(**choices) -> None:
    try:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh = path.with_suffix(".tmp")
        fresh.write_text(json.dumps({**load(), **choices}, indent=2), encoding="utf-8")
        fresh.replace(path)
    except OSError:
        logger.warning("Settings could not be saved")
