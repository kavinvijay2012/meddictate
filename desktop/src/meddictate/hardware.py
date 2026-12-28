"""Find this PC's processor and graphics card, and time which one runs each model faster.

The names alone do not say which is faster: on one test PC the graphics card won for the
Cohere speech model and the grammar model, and lost for Parakeet. So each model is timed once
on both, and the winner is remembered until the hardware or ONNX Runtime changes.
Works with AMD, Intel and NVIDIA cards (WebGPU over Direct3D 12). Nothing leaves the PC.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import platform
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

logger = logging.getLogger(__name__)
Engine = TypeVar("Engine")

ROUNDS = 3
MIN_GAIN = 0.9  # the graphics card must need less than 90% of the processor's time
MAX_CRASHES = 2  # unfinished tests before the graphics card is left alone
_lock = threading.RLock()


@dataclass(frozen=True)
class Gpu:
    name: str
    device: Any = None  # ONNX Runtime's handle


def cpu_name() -> str:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor() or "processor"


@functools.lru_cache(maxsize=1)
def gpu() -> Gpu | None:
    """The best graphics card ONNX Runtime can use, if there is one."""
    try:
        import onnxruntime as ort
        import onnxruntime_ep_webgpu as webgpu

        ort.register_execution_provider_library("meddictate_webgpu", webgpu.get_library_path())
        cards = [
            d for d in ort.get_ep_devices()
            if d.ep_name == webgpu.get_ep_name() and d.device.type == ort.OrtHardwareDeviceType.GPU
        ]
    except Exception:
        logger.warning("The graphics card cannot be used; running on the processor", exc_info=True)
        return None
    if not cards:
        return None
    best = max(cards, key=lambda d: d.device.metadata.get("Discrete") == "1")
    return Gpu(best.device.metadata.get("Description") or best.device.vendor or "graphics card", best)


def use_gpu(options) -> None:
    """Make an ONNX Runtime session with these options run on the graphics card."""
    options.log_severity_level = 3  # it warns about every small step it leaves to the processor
    options.add_provider_for_devices([gpu().device], {})


def sample_sound(seconds: float) -> np.ndarray:
    """A buzz with changing loudness. What is said does not affect how long a model takes."""
    t = np.arange(int(seconds * 16000)) / 16000
    buzz = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 20))
    return (0.08 * buzz * (1 + np.sin(2 * np.pi * 3 * t))).astype(np.float32)


# ---- Remembered results -------------------------------------------------------------


def _path() -> Path:
    return Path(os.environ.get("MEDDICTATE_SPEED_TEST") or Path.home() / ".meddictate" / "speed_test.json")


def _computer() -> dict:
    import onnxruntime as ort

    card = gpu()
    return {"cpu": cpu_name(), "gpu": card.name if card else None, "onnxruntime": ort.__version__}


def _results() -> dict:
    """Earlier results, or nothing if they are from different hardware."""
    try:
        saved = json.loads(_path().read_text(encoding="utf-8"))
        if saved["computer"] == _computer() and all(isinstance(r, dict) for r in saved["models"].values()):
            return saved["models"]
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        logger.warning("The saved speed test could not be read; testing again")
    return {}


def _remember(model: str, result: dict) -> None:
    try:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh = path.with_suffix(".tmp")
        content = {"computer": _computer(), "models": {**_results(), model: result}}
        fresh.write_text(json.dumps(content, indent=2), encoding="utf-8")
        fresh.replace(path)
    except OSError:
        logger.warning("The speed test result could not be saved")


def forget_results() -> None:
    _path().unlink(missing_ok=True)


def explain(model: str) -> str:
    """One line for the window about the speed test of this model, or nothing."""
    result = _results().get(model, {})
    if "gpu_ms" not in result:
        return ""
    return f"processor {result['cpu_ms']:.0f} ms, graphics card {result['gpu_ms']:.0f} ms"


# ---- The speed test -----------------------------------------------------------------


def _time(engine: Engine, run: Callable[[Engine], Any], give_up_ms: float = float("inf")) -> tuple[float, Any]:
    """The best of a few rounds, so that other work on the PC matters less."""
    output, best = run(engine), float("inf")  # the first run also prepares the card, so it does not count
    for _ in range(ROUNDS):
        start = time.perf_counter()
        output = run(engine)
        best = min(best, (time.perf_counter() - start) * 1000)
        if best > give_up_ms:
            break
    return best, output


def fastest(
    model: str,
    wanted: str,
    build: Callable[[bool], Engine],
    run: Callable[[Engine], Any],
    agree: Callable[[Any, Any], bool] = lambda a, b: a == b,
    available: Callable[[], bool] = lambda: gpu() is not None,
) -> tuple[Engine, bool]:
    """Load a model where it runs faster. Returns it and whether it is on the graphics card.

    build(on_gpu) loads the model, run(engine) does typical work and returns its result.
    The card is only used if its result agrees with the processor's.
    """
    if wanted == "cpu" or not available():
        return build(False), False
    with _lock:
        result = _results().get(model, {})
        if wanted == "auto" and "use_gpu" not in result:
            result = _test(model, result.get("unfinished", 0), build, run, agree)
        if wanted != "auto" or result["use_gpu"]:
            try:
                engine = build(True)
                run(engine)  # the first run is slow, so do it before anyone dictates
                return engine, True
            except Exception:
                logger.exception("%s failed on the graphics card; using the processor", model)
        return build(False), False


def _test(model: str, unfinished: int, build, run, agree) -> dict:
    if unfinished >= MAX_CRASHES:
        logger.warning("Testing %s on the graphics card never finished; using the processor", model)
        return {"use_gpu": False}
    engine = build(False)
    cpu_ms, expected = _time(engine, run)
    del engine  # never hold two copies of a large model
    # A bad graphics driver can take the whole app down. This note is what is left if so.
    _remember(model, {"unfinished": unfinished + 1})
    result: dict = {"use_gpu": False, "cpu_ms": round(cpu_ms, 1)}
    try:
        engine = build(True)
        gpu_ms, output = _time(engine, run, give_up_ms=cpu_ms * 2)
        del engine
        result["gpu_ms"] = round(gpu_ms, 1)
        if not agree(expected, output):
            result["problem"] = "the graphics card gave a different result"
        else:
            result["use_gpu"] = gpu_ms < cpu_ms * MIN_GAIN
    except Exception as exc:
        logger.warning("%s does not run on the graphics card", model, exc_info=True)
        result["problem"] = f"{type(exc).__name__}: {exc}"[:300]
    _remember(model, result)
    logger.info("Speed test for %s: %s", model, result)
    return result
