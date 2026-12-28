"""Local WebSocket dictation server (FastAPI + uvicorn) with continuous live streaming.

Supports TWO dictation modes over `/ws/dictate?token=<TOKEN>`:
1. **Continuous Live Mode** (default — 1 button on phone, never need to press Stop):
   - Client sends `{"type": "start", "mode": "continuous"}`
   - Client streams 16 kHz PCM16 binary audio frames continuously
   - Server runs ContinuousSpeechChunker (VAD pause detection) and automatically
     transcribes & types each phrase live at the Windows cursor in a background queue
     while continuing to listen without dropping audio.
   - Client sends `{"type": "stop"}` only when done dictating.
2. **Manual Commit Mode** (Push-to-Talk):
   - Client sends `{"type": "start", "mode": "manual"}`, streams PCM16, then `{"type": "commit"}`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from dataclasses import replace
from typing import Callable

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from . import hardware
from .asr_engine import LocalMedicalASR
from .config import PHONE_AI_MODEL_ID, SHERPA_MODEL_ID, SPECIALTY_PROMPTS, Settings
from .medical_formatter import MedicalFormatter
from .note_cleanup import SPEED_KEY, NoteCleaner, model_folder
from .pairing import PairingSession
from .sherpa_engine import SherpaStreamingEngine
from .streaming import ChunkerConfig, ContinuousSpeechChunker
from .typer_win import MAX_REPLACE, WindowsCursorTyper
from .voice_setup import (
    MAX_CLIP_BYTES,
    BackgroundFilter,
    SetupError,
    VoiceProfile,
    build_profile,
    setup_steps,
    words_matched,
)

from .word_fix import NO_GUESS, NOT_CHANGED, NOTHING_UNCLEAR, choose_word, last_mark, parse_command

logger = logging.getLogger(__name__)


def _same(given: str, expected: str) -> bool:
    return secrets.compare_digest(given.encode(), expected.encode())


# With automatic grammar, a phrase is fixed and typed as soon as it is heard. Only a scrap too
# short to judge ("the nodule") waits this long for the words after it.
SCRAP_WAIT_SEC = 0.6
MIN_PHRASE_WORDS = 5
MAX_CLEAN_SEC = 4.0  # after this, type what was heard


class DictationServer:
    """Coordinates WebSocket audio streaming, local ASR inference, and cursor typing."""

    def __init__(
        self,
        settings: Settings,
        pairing: PairingSession,
        asr: LocalMedicalASR | None = None,
        sherpa: SherpaStreamingEngine | None = None,
        formatter: MedicalFormatter | None = None,
        typer: WindowsCursorTyper | None = None,
        on_event: Callable[[dict], None] | None = None,
    ) -> None:
        self.settings = settings
        self.pairing = pairing
        self.asr = asr or LocalMedicalASR(settings)
        self.sherpa = sherpa or SherpaStreamingEngine()
        self.formatter = formatter or MedicalFormatter()
        self.formatter.set_specialty(settings.specialty)
        self.asr.vocabulary = self.formatter.vocab_corrector
        self.typer = typer or WindowsCursorTyper(mode=settings.typing_mode)
        # The end of what was typed, for "correct word"; kept when the phone reconnects
        self._recent_typed = ""
        self.on_event = on_event
        self.active_clients = 0
        self._recent_context = ""
        self.cleaner: NoteCleaner | None = None
        self.background: BackgroundFilter | None = None
        self._use_profile(VoiceProfile.load(settings.voice_profile_path))
        self.app = self._build_app()

    def _use_profile(self, profile: VoiceProfile | None) -> None:
        self.background = BackgroundFilter(profile) if profile else None

    @property
    def cleaning(self) -> bool:
        return self.settings.auto_clean and self.cleaner is not None

    def load_cleaner(self) -> None:
        """Load the grammar model if it was downloaded and automatic grammar is on."""
        folder = model_folder(self.settings.models_dir)
        if self.settings.auto_clean and self.cleaner is None and folder.exists():
            try:
                cleaner = NoteCleaner.load(folder, self.settings.device)
                cleaner.clean_text("The patient is here today.")  # the first run is slow
                self.cleaner = cleaner
            except Exception:
                logger.exception("Grammar model could not be loaded; typing without grammar fixes")

    def speed_notes(self) -> list[str]:
        """Where the models run on this PC and why, for the window."""
        rows = []
        if not (self.is_phone_ai_active or self.is_sherpa_active):
            rows.append(("Speech", self.asr.on_gpu, self.asr.speed_key))
        if self.cleaner is not None:
            rows.append(("Grammar", self.cleaner.on_gpu, SPEED_KEY))
        card = hardware.gpu()
        notes = []
        for what, on_gpu, key in rows:
            where = f"graphics card ({card.name})" if on_gpu and card else f"processor ({hardware.cpu_name()})"
            measured = hardware.explain(key)
            notes.append(f"{what} runs on the {where}." + (f" Speed test: {measured}." if measured else ""))
        return notes

    @property
    def filter_on(self) -> bool:
        return self.background is not None and self.background.profile.enabled

    def _new_chunker(self) -> ContinuousSpeechChunker:
        if not self.filter_on:
            return ContinuousSpeechChunker()
        profile = self.background.profile
        return ContinuousSpeechChunker(
            ChunkerConfig(
                speech_rms_threshold=profile.speech_cutoff,
                voice_gate=profile.phrase_gate * 0.7,
                # Words can start softly before they reach the gate
                preroll_sec=0.30,
            )
        )

    def _finish_setup(self, steps: list[dict], clips: list[bytearray]) -> dict:
        """Turn the recordings into a profile. Raises SetupError with advice if they are not usable."""
        by_kind = {k: [bytes(c) for s, c in zip(steps, clips) if s["kind"] == k] for k in ("room", "say", "quiet")}
        if len(clips) != len(steps):
            raise SetupError("The setup was not finished. Please try again.")
        profile = build_profile(by_kind["room"][0], by_kind["say"], by_kind["quiet"][0])
        heard = []
        for step, clip in zip(steps, clips):
            if step["kind"] != "room":
                text = self.asr.transcribe_pcm16(bytes(clip), self.settings.sample_rate, "").text
                heard.append({"said": step["text"], "heard": self.formatter.format(text)})
        match = sum(words_matched(h["said"], h["heard"]) for h in heard) / len(heard)
        if match < 0.6:
            raise SetupError("I could not make out the phrases. Hold the phone closer and read them as shown.")
        profile.save(self.settings.voice_profile_path)
        self._use_profile(profile)
        return {"type": "setup_done", "understood": round(match * 100), "phrases": heard, "filter": True}

    @property
    def is_phone_ai_active(self) -> bool:
        return self.settings.model_name_or_path == PHONE_AI_MODEL_ID

    @property
    def is_sherpa_active(self) -> bool:
        return self.settings.model_name_or_path == SHERPA_MODEL_ID

    @property
    def active_asr_status(self) -> dict:
        if self.is_phone_ai_active:
            return {
                "loaded": True,
                "model": "iPhone Neural Engine (on-device)",
                "device": "iphone-ane",
                "compute_type": "coreml",
                "specialty": self.settings.specialty,
            }
        return self.sherpa.status_info if self.is_sherpa_active else self.asr.status_info

    def load_active_model(self, model_name: str | None = None) -> None:
        if model_name is not None:
            self.settings.model_name_or_path = model_name
        if self.is_phone_ai_active:
            return
        if self.is_sherpa_active:
            self.sherpa.load()
        else:
            self.asr.load(self.settings.model_name_or_path)
        self.load_cleaner()

    def _emit(self, payload: dict) -> None:
        if self.on_event:
            try:
                self.on_event(payload)
            except Exception:
                logger.exception("Error in UI event callback")

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="MedDictate Local Server", version="0.2.0")

        @app.get("/health")
        async def health() -> dict:
            return {
                "ok": True,
                "asr": self.active_asr_status,
                "auto_type_enabled": self.settings.auto_type_enabled,
                "active_clients": self.active_clients,
                "specialties": list(SPECIALTY_PROMPTS.keys()),
            }

        @app.get("/phone", response_class=HTMLResponse)
        @app.get("/test", response_class=HTMLResponse)
        async def phone_live_page(request: Request, token: str = Query(default="")) -> str:
            """One-tap continuous live dictation page for iPhone Safari or local browser."""
            # Only this PC may open the page without the pairing code. Anyone else on the
            # Wi-Fi who was given the code here could type into this PC.
            on_this_pc = request.client is not None and request.client.host in ("127.0.0.1", "::1")
            if not (_same(token, self.pairing.token) or (on_this_pc and not token)):
                raise HTTPException(403, "Scan the QR code in the MedDictate window to connect.")
            active_token = self.pairing.token
            spec_options = "\n".join(
                f'        <option value="{name}"{" selected" if name == self.settings.specialty else ""}>{name.capitalize()}</option>'
                for name in SPECIALTY_PROMPTS
            )
            return (
                _PHONE_LIVE_HTML.replace("__TOKEN__", active_token).replace("__SPECIALTY_OPTIONS__", spec_options)
            )

        @app.websocket("/ws/dictate")
        async def ws_dictate(ws: WebSocket, token: str = Query(default="")) -> None:
            if not _same(token, self.pairing.token):
                await ws.close(code=4401, reason="Invalid pairing token")
                return

            await ws.accept()
            self.active_clients += 1
            self._emit({"type": "client_connected", "active_clients": self.active_clients})

            mode = "continuous"
            manual_buffer = bytearray()
            chunker = self._new_chunker()
            steps: list[dict] = []
            clips: list[bytearray] = []
            phrase_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
            sherpa_session = None
            expect_capital = True

            async def _safe_send(payload: dict) -> None:
                try:
                    await ws.send_json(payload)
                except Exception:
                    pass

            async def _type_at_cursor(text: str, append_space: bool = True) -> None:
                await asyncio.get_running_loop().run_in_executor(None, self.typer.type_text, text, append_space)
                space = " " if append_space and not text.endswith(("\n", " ")) else ""
                self._recent_typed = (self._recent_typed + text + space)[-MAX_REPLACE:]

            async def _correct_word(said: str) -> None:
                """Replace the last unclear mark that was typed."""
                mark = last_mark(self._recent_typed)
                word = choose_word(mark[0], said, self.formatter.vocab_corrector) if mark else None
                if mark is None or word is None:
                    reply = {"type": "correction", "ok": False, "message": NO_GUESS if mark else NOTHING_UNCLEAR}
                else:
                    before, after = self._recent_typed[: mark.start()], self._recent_typed[mark.end() :]
                    if before.rstrip(" ")[-1:] in ("", ".", "!", "?", "\n"):
                        word = word[0].upper() + word[1:]
                    loop = asyncio.get_running_loop()
                    problem = await loop.run_in_executor(None, self.typer.replace_mark, mark[0], word, len(after))
                    if problem:
                        reply = {"type": "correction", "ok": False, "message": NOT_CHANGED.format(problem)}
                    else:
                        self._recent_typed = before + word + after
                        reply = {"type": "correction", "ok": True, "old": mark[0], "word": word}
                # The reason only, never the dictated words
                logger.info("Correct word: %s", "done" if reply["ok"] else reply["message"])
                await _safe_send(reply)
                self._emit(reply)

            async def _emit_instant_delta(delta) -> None:
                typed = False
                if delta.text and self.settings.auto_type_enabled:
                    loop = asyncio.get_running_loop()
                    await _type_at_cursor(delta.text)
                    typed = True
                payload = {
                    "type": "transcript",
                    "raw": delta.text,
                    "formatted": delta.text,
                    "typed": typed,
                    "duration_sec": 0.0,
                    "inference_ms": round(delta.inference_ms, 1),
                }
                await _safe_send(payload)
                self._emit(payload)

            async def _transcribe_and_type(pcm_bytes: bytes) -> None:
                if not pcm_bytes:
                    return
                if mode != "manual" and self.filter_on:
                    reason = self.background.why_ignore(pcm_bytes)
                    if reason:
                        # Always say so: silently losing dictation would be worse than noise
                        await _safe_send({"type": "ignored", "reason": reason})
                        self._emit({"type": "ignored", "reason": reason})
                        return
                await _safe_send({"type": "status", "state": "transcribing"})
                self._emit({"type": "status", "state": "transcribing"})

                loop = asyncio.get_running_loop()
                if early and early["phrase"] == (pcm_bytes, self._recent_context):
                    result = await early["result"]
                else:
                    result = await loop.run_in_executor(
                        None,
                        self.asr.transcribe_pcm16,
                        pcm_bytes,
                        self.settings.sample_rate,
                        self._recent_context,
                    )

                nonlocal expect_capital
                doubts = result.doubts if self.settings.mark_unclear else []
                heard = result.text
                command = parse_command(heard)
                said = ""
                if command:
                    heard = command.before
                    if command.said:
                        skipped = len(result.text.split()) - len(command.said.split())
                        moved = [replace(d, position=d.position - skipped) for d in doubts if d.position >= skipped]
                        said = self.formatter.format(command.said, doubts=moved, capitalize_start=False)
                    doubts = [d for d in doubts if d.position + d.length <= len(heard.split())]
                formatted = self.formatter.format(
                    heard,
                    doubts=doubts,
                    strip_auto_trailing_period=(mode == "continuous"),
                    capitalize_start=expect_capital,
                )
                if formatted:
                    expect_capital = formatted[-1] in ".!?\n:"
                piece = {
                    "raw": heard,
                    "formatted": formatted,
                    "duration_sec": round(result.duration_sec, 2),
                    "inference_ms": round(result.inference_ms, 1),
                }
                if not (mode == "continuous" and self.cleaning):
                    await _release()
                    await output.join()
                    if formatted or not command:
                        await _type_out(piece)
                elif formatted:
                    held.append(piece)
                    words = sum(len(p["formatted"].split()) for p in held)
                    if formatted[-1] in ".!?\n" or words >= MIN_PHRASE_WORDS:
                        await _release()
                    else:
                        _release_after_pause()
                if command:
                    await _release()
                    await output.put({"correct": said})
                next_state = "listening" if mode == "continuous" else "idle"
                await _safe_send({"type": "status", "state": next_state})
                self._emit({"type": "status", "state": next_state})

            # A phrase whose transcription began before its pause was long enough to be sure
            early: dict = {}

            def _start_early(phrase: bytes) -> None:
                if not phrase_queue.empty() or (early and not early["result"].done()):
                    return  # this PC is busy enough
                context = self._recent_context
                early["phrase"] = (phrase, context)
                early["result"] = asyncio.get_running_loop().run_in_executor(
                    None, self.asr.transcribe_pcm16, phrase, self.settings.sample_rate, context
                )

            # With automatic grammar, each phrase is fixed before it is typed
            held: list[dict] = []
            output: asyncio.Queue[dict | str | None] = asyncio.Queue()
            pause_timer: asyncio.Task | None = None

            async def _release() -> None:
                """Hand the held text over to be fixed and typed."""
                nonlocal pause_timer
                if pause_timer is not None and pause_timer is not asyncio.current_task():
                    pause_timer.cancel()
                pause_timer = None
                if held:
                    pieces = held[:]
                    held.clear()
                    text = ""
                    for piece in pieces:
                        text += ("" if not text or text.endswith("\n") else " ") + piece["formatted"]
                    await output.put(
                        {
                            "raw": " ".join(p["raw"] for p in pieces),
                            "formatted": text,
                            "duration_sec": round(sum(p["duration_sec"] for p in pieces), 2),
                            "inference_ms": round(sum(p["inference_ms"] for p in pieces), 1),
                            "clean": True,
                        }
                    )

            def _release_after_pause() -> None:
                nonlocal pause_timer

                async def _wait() -> None:
                    await asyncio.sleep(SCRAP_WAIT_SEC)
                    while chunker.speaking or not phrase_queue.empty():
                        await asyncio.sleep(0.2)
                    await _release()

                if pause_timer is not None:
                    pause_timer.cancel()
                pause_timer = asyncio.create_task(_wait())

            async def _type_out(piece: dict) -> None:
                text = piece["formatted"]
                loop = asyncio.get_running_loop()
                if text and piece.pop("clean", False) and self.cleaner is not None:
                    started = loop.time()
                    try:
                        fixed = await asyncio.wait_for(
                            loop.run_in_executor(None, self.cleaner.clean_text, text), MAX_CLEAN_SEC
                        )
                    except Exception:
                        logger.warning("Grammar fix failed or was too slow; typing what was heard")
                        fixed = text
                    if fixed != text:
                        piece["said"], text = text, fixed
                    piece["cleanup_ms"] = round((loop.time() - started) * 1000)
                typed = False
                if text:
                    self._recent_context = f"{self._recent_context} {text}"[-400:]
                    if self.settings.auto_type_enabled:
                        await _type_at_cursor(text)
                        typed = True
                payload = {"type": "transcript", **piece, "formatted": text, "typed": typed}
                await _safe_send(payload)
                self._emit(payload)

            async def _output_worker() -> None:
                while True:
                    item = await output.get()
                    try:
                        if item is None:
                            return
                        if isinstance(item, str):  # a line break button, kept in order with the text
                            await _type_at_cursor(item, append_space=False)
                        elif "correct" in item:
                            await _correct_word(item["correct"])
                        else:
                            await _type_out(item)
                    except Exception:
                        logger.exception("Error typing text")
                    finally:
                        output.task_done()

            async def _worker() -> None:
                while True:
                    pcm_bytes = await phrase_queue.get()
                    if pcm_bytes is None:
                        phrase_queue.task_done()
                        break
                    try:
                        await _transcribe_and_type(pcm_bytes)
                    except Exception:
                        logger.exception("Error transcribing continuous phrase")
                    finally:
                        phrase_queue.task_done()

            worker_task = asyncio.create_task(_worker())
            output_task = asyncio.create_task(_output_worker())

            await _safe_send(
                {
                    "type": "connected",
                    "asr": self.active_asr_status,
                    "auto_type": self.settings.auto_type_enabled,
                    "specialty": self.settings.specialty,
                    "voice_setup": self.background is not None,
                    "filter": self.filter_on,
                }
            )

            try:
                while True:
                    timeout = self.settings.idle_timeout_sec
                    if timeout and timeout > 0:
                        try:
                            message = await asyncio.wait_for(ws.receive(), timeout=timeout)
                        except asyncio.TimeoutError:
                            await _safe_send(
                                {
                                    "type": "error",
                                    "message": "Session timed out due to inactivity. Re-scan QR to reconnect.",
                                }
                            )
                            await ws.close(code=4408, reason="Idle timeout")
                            self._emit({"type": "idle_timeout"})
                            break
                    else:
                        message = await ws.receive()
                    if message["type"] == "websocket.disconnect":
                        break

                    if message.get("bytes") is not None:
                        raw_pcm = message["bytes"]
                        if mode == "setup":
                            if clips and len(clips[-1]) < MAX_CLIP_BYTES:
                                clips[-1].extend(raw_pcm)
                        elif mode == "idle":
                            pass  # audio still arriving after Stop
                        elif mode == "continuous" and self.is_sherpa_active:
                            if sherpa_session is None:
                                sherpa_session = self.sherpa.create_session()
                            loop = asyncio.get_running_loop()
                            deltas = await loop.run_in_executor(
                                None, sherpa_session.feed_pcm16, raw_pcm, self.settings.sample_rate
                            )
                            for delta in deltas:
                                await _emit_instant_delta(delta)
                        elif mode == "continuous":
                            for phrase in chunker.feed(raw_pcm):
                                await phrase_queue.put(phrase)
                            if likely := chunker.likely_phrase():
                                _start_early(likely)
                        else:
                            manual_buffer.extend(raw_pcm)
                        continue

                    raw_text = message.get("text")
                    if not raw_text:
                        continue

                    try:
                        cmd = json.loads(raw_text)
                    except json.JSONDecodeError:
                        await _safe_send({"type": "error", "message": "Invalid JSON message"})
                        continue

                    msg_type = cmd.get("type")

                    if msg_type == "start":
                        mode = cmd.get("mode", "continuous")
                        expect_capital = True
                        manual_buffer.clear()
                        chunker = self._new_chunker()
                        if sherpa_session is not None:
                            sherpa_session.reset()
                        elif mode == "continuous" and self.is_sherpa_active:
                            sherpa_session = self.sherpa.create_session()
                        await _safe_send({"type": "status", "state": "listening"})
                        self._emit({"type": "status", "state": "listening"})

                    elif msg_type == "setup_start":
                        await phrase_queue.join()
                        mode = "setup"
                        steps, clips = setup_steps(self.settings.specialty), [bytearray()]
                        await _safe_send({"type": "setup_steps", "steps": steps})

                    elif msg_type == "setup_next" and mode == "setup":
                        if len(clips) < len(steps):
                            clips.append(bytearray())

                    elif msg_type == "setup_finish" and mode == "setup":
                        mode = "idle"
                        try:
                            loop = asyncio.get_running_loop()
                            reply = await loop.run_in_executor(None, self._finish_setup, steps, clips)
                        except SetupError as exc:
                            reply = {"type": "setup_failed", "message": str(exc)}
                        except Exception:
                            logger.exception("Voice setup failed")
                            reply = {"type": "setup_failed", "message": "Something went wrong. Please try again."}
                        clips = []
                        await _safe_send(reply)
                        self._emit({"type": reply["type"]})

                    elif msg_type == "setup_cancel":
                        mode, clips = "idle", []

                    elif msg_type == "set_filter" and self.background is not None:
                        self.background.profile.enabled = bool(cmd.get("on"))
                        self.background.profile.save(self.settings.voice_profile_path)
                        await _safe_send({"type": "filter_updated", "filter": self.filter_on})

                    elif msg_type == "stop":
                        if mode == "continuous" and self.is_sherpa_active and sherpa_session is not None:
                            loop = asyncio.get_running_loop()
                            tail_delta = await loop.run_in_executor(None, sherpa_session.flush)
                            if tail_delta is not None:
                                await _emit_instant_delta(tail_delta)
                        elif mode == "continuous":
                            tail = chunker.flush()
                            if tail:
                                await phrase_queue.put(tail)
                            await phrase_queue.join()
                            await _release()
                            await output.join()
                        mode = "idle"
                        await _safe_send({"type": "status", "state": "idle"})
                        self._emit({"type": "status", "state": "idle"})

                    elif msg_type == "cancel":
                        manual_buffer.clear()
                        chunker.reset()
                        if sherpa_session is not None:
                            sherpa_session.reset()
                        await _safe_send({"type": "status", "state": "idle"})
                        self._emit({"type": "status", "state": "idle"})

                    elif msg_type == "set_specialty":
                        specialty = cmd.get("specialty", "general")
                        if specialty in SPECIALTY_PROMPTS:
                            self.settings.specialty = specialty
                            self.formatter.set_specialty(specialty)
                            await _safe_send({"type": "specialty_updated", "specialty": specialty})
                            self._emit({"type": "specialty_updated", "specialty": specialty})

                    elif msg_type == "command":
                        action = cmd.get("action")
                        breaks = {"newline": "\n", "new_paragraph": "\n\n"}
                        if self.settings.auto_type_enabled and action in breaks:
                            await _release()
                            await output.put(breaks[action])
                            await output.join()
                            expect_capital = True

                    elif msg_type == "text":
                        # Instant text transcribed locally on the iPhone's Apple Neural Engine (WhisperKit)
                        raw_from_phone = str(cmd.get("text", "")).strip()
                        phone_ms = float(cmd.get("inference_ms", 0.0))
                        formatted = self.formatter.format(raw_from_phone)
                        typed = False
                        if formatted:
                            self._recent_context = f"{self._recent_context} {formatted}"[-400:]
                            if self.settings.auto_type_enabled:
                                loop = asyncio.get_running_loop()
                                await _type_at_cursor(formatted)
                                typed = True
                        payload = {
                            "type": "transcript",
                            "raw": raw_from_phone,
                            "formatted": formatted,
                            "typed": typed,
                            "duration_sec": 0.0,
                            "inference_ms": round(phone_ms, 1),
                            "source": "iphone-ane",
                        }
                        await _safe_send(payload)
                        self._emit(payload)

                    elif msg_type == "commit":
                        if mode == "continuous":
                            pcm_bytes = chunker.flush() or b""
                        else:
                            pcm_bytes = bytes(manual_buffer)
                            manual_buffer.clear()
                        await _transcribe_and_type(pcm_bytes)

            except WebSocketDisconnect:
                pass
            finally:
                await phrase_queue.put(None)
                await worker_task
                # Dictation still being held must reach the note even if the phone drops out
                await _release()
                await output.put(None)
                await output_task
                # Wipe in-memory transcript context when the phone disconnects
                self._recent_context = ""
                self.active_clients = max(0, self.active_clients - 1)
                self._emit({"type": "client_disconnected", "active_clients": self.active_clients})

        return app


_PHONE_LIVE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <meta name="theme-color" content="#9dabd8" />
  <title>MedDictate</title>
  <style>
    /* Same palette as theme.py: a ceil blue frame, a white note, red only while the mic is live */
    :root { --ceil: #9dabd8; --soft: #c9d2ec; --pale: #e6eaf6; --ink: #18214a; --ink-soft: #2f3a6b; --grey: #5b6488; --canary: #ffe372; --live: #c22f2a; }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body { margin: 0; background: var(--ceil); color: var(--ink); font: 1rem/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI Variable Text", "Segoe UI", sans-serif; }
    button, select { font: inherit; color: inherit; border: 0; cursor: pointer; touch-action: manipulation; }
    button:disabled { cursor: default; }
    :focus-visible { outline: 3px solid var(--ink); outline-offset: 2px; }
    .page { height: 100vh; height: 100dvh; max-width: 640px; margin: 0 auto; display: flex; flex-direction: column; }

    .top { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; padding: calc(0.7rem + env(safe-area-inset-top)) 1rem 0.7rem; }
    .status { display: flex; align-items: center; gap: 0.55rem; font-weight: 650; }
    .dot { flex: none; width: 11px; height: 11px; border-radius: 50%; border: 2px solid var(--ink); }
    .dot.ok { background: var(--ink); }
    .dot.live { background: var(--live); border-color: var(--live); }
    .top select { min-height: 44px; max-width: 48%; padding: 0 0.7rem; border-radius: 10px; background: var(--soft); }

    .note { flex: 1; min-height: 0; overflow-y: auto; background: #fff; padding: 1.3rem 1.25rem; overflow-wrap: anywhere; }
    .entry { margin-bottom: 1rem; }
    .words { font: 1.2rem/1.5 ui-serif, Cambria, serif; font-variant-numeric: lining-nums; white-space: pre-wrap; }
    .words mark { background: var(--canary); color: inherit; border-radius: 3px; padding: 0 0.15em; }
    .meta, .notice { color: var(--grey); font-size: 0.9rem; }
    .notice { margin-bottom: 1rem; }
    .intro h1 { margin: 0 0 0.5rem; font-size: 1.5rem; line-height: 1.2; letter-spacing: -0.01em; text-wrap: balance; }
    .intro p { margin: 0 0 0.7rem; color: var(--grey); max-width: 34em; }

    .dock { padding: 0.7rem 1rem calc(0.5rem + env(safe-area-inset-bottom)); display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
    .dock > .wide { grid-column: 1 / -1; }
    #level { display: block; width: 100%; height: 34px; }
    #subText { text-align: center; color: var(--ink-soft); font-size: 0.95rem; min-height: 1.4em; }
    .quiet { min-height: 48px; border-radius: 10px; background: var(--soft); font-weight: 600; }
    .main { min-height: 72px; border-radius: 16px; background: var(--ink); color: #fff; font-size: 1.25rem; font-weight: 650; }
    .main.live { background: var(--live); }
    .main:active, .quiet:active { transform: scale(0.985); }
    .main:disabled { opacity: 0.5; }
    .text { min-height: 44px; padding: 0; background: none; font-size: 0.95rem; white-space: nowrap; }
    .text:disabled { color: var(--ink-soft); }

    #setup { position: fixed; inset: 0; background: var(--ceil); display: none; flex-direction: column; padding: env(safe-area-inset-top) 0 env(safe-area-inset-bottom); }
    #setup.open { display: flex; }
    #setup > * { width: 100%; max-width: 640px; margin: 0 auto; }
    #setupCount { padding: 1rem 1.25rem; min-height: 3.4rem; font-weight: 650; }
    .setup-sheet { flex: 1; min-height: 0; overflow-y: auto; background: #fff; padding: 1.6rem 1.25rem; }
    #setupText { font: 1.7rem/1.4 ui-serif, Cambria, serif; font-variant-numeric: lining-nums; }
    #setupText.message { font: 650 1.35rem/1.35 -apple-system, "Segoe UI", sans-serif; }
    #setupList { margin-top: 1rem; color: var(--grey); line-height: 1.6; }
    #setupTimer { height: 6px; margin-top: 1.5rem; border-radius: 3px; background: var(--pale); display: none; }
    #setupTimer.run { display: block; }
    #setupTimer::after { content: ""; display: block; height: 100%; border-radius: 3px; background: var(--ink); transform-origin: left; }
    #setupTimer.run::after { animation: fill 5.5s linear both; }
    @keyframes fill { from { transform: scaleX(0); } }
    .setup-buttons { display: grid; gap: 0.6rem; padding: 0.8rem 1rem; }

    /* A phone on its side: the note on the left, the controls on the right */
    @media (orientation: landscape) and (max-height: 520px) {
      .page { max-width: none; display: grid; grid-template: auto 1fr / 1fr 300px; padding-left: env(safe-area-inset-left); padding-right: env(safe-area-inset-right); }
      .top { grid-column: 2; padding-top: 0.6rem; font-size: 0.9rem; }
      .note { grid-column: 1; grid-row: 1 / 3; }
      .dock { grid-column: 2; align-content: end; gap: 0.35rem 0.6rem; overflow-y: auto; }
      .main { min-height: 56px; }
      #level { height: 22px; }
    }
    @media (prefers-reduced-motion: reduce) { .main:active, .quiet:active { transform: none; } }
  </style>
</head>
<body>
  <div class="page">
    <header class="top">
      <div class="status" role="status"><span class="dot" id="dot"></span><span id="statusText">Connecting</span></div>
      <select id="spec" aria-label="Specialty">
__SPECIALTY_OPTIONS__
      </select>
    </header>

    <main class="note" id="feed">
      <div class="intro" id="hint">
        <h1>Click where the text should go on your PC, then start dictating.</h1>
        <p>Talk naturally and pause when you like. Each phrase is typed on the PC and shown here.</p>
        <p>Say "period", "comma" or "new line" when you want one.</p>
      </div>
    </main>

    <div class="dock">
      <canvas id="level" class="wide" aria-hidden="true"></canvas>
      <div id="subText" class="wide" role="status"></div>
      <button class="quiet" onclick="sendCmd('newline')">New line</button>
      <button class="quiet" onclick="sendCmd('new_paragraph')">New paragraph</button>
      <button id="micBtn" class="main wide" disabled>Start dictating</button>
      <button id="setupBtn" class="text">Voice setup (1 min)</button>
      <button id="filterBtn" class="text" disabled>Noise filter: off</button>
    </div>
  </div>

  <div id="setup" role="dialog" aria-modal="true" aria-label="Voice setup">
    <div id="setupCount"></div>
    <div class="setup-sheet">
      <div id="setupText" aria-live="polite"></div>
      <div id="setupTimer"></div>
      <div id="setupList"></div>
    </div>
    <div class="setup-buttons">
      <button id="setupNext" class="main">Next</button>
      <button id="setupClose" class="quiet">Cancel</button>
    </div>
  </div>

<script>
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const wsUrl = `${proto}://${location.host}/ws/dictate?token=__TOKEN__`;
  const dot = document.getElementById('dot');
  const statusText = document.getElementById('statusText');
  const subText = document.getElementById('subText');
  const feed = document.getElementById('feed');
  const hint = document.getElementById('hint');
  const micBtn = document.getElementById('micBtn');
  const spec = document.getElementById('spec');

  const setup = document.getElementById('setup');
  const setupBtn = document.getElementById('setupBtn');
  const setupNext = document.getElementById('setupNext');
  const setupClose = document.getElementById('setupClose');
  const setupCount = document.getElementById('setupCount');
  const setupText = document.getElementById('setupText');
  const setupList = document.getElementById('setupList');
  const filterBtn = document.getElementById('filterBtn');
  let hasSetup = false, filterOn = false, inSetup = false, steps = [], step = 0, stepTimer;

  const setupTimer = document.getElementById('setupTimer');
  const level = document.getElementById('level');
  const READY = 'Tap once. It keeps listening until you stop it.';
  subText.textContent = READY;

  let ws, live = false, audioCtx, processor, source, stream;

  function showStatus(kind, text) {
    dot.className = 'dot ' + kind;
    statusText.textContent = text;
    micBtn.disabled = !live && !kind;
  }

  // Newest at the bottom, like the note itself, unless the reader has scrolled back
  function addToFeed(node) {
    const atEnd = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 60;
    hint.remove();
    feed.append(node);
    if (atEnd) feed.scrollTop = feed.scrollHeight;
  }

  function addNotice(text) {
    const note = document.createElement('div');
    note.className = 'notice';
    note.textContent = text;
    addToFeed(note);
  }

  // The microphone's real loudness, so it is plain to see that it hears you
  const levels = [];
  function drawLevel(samples) {
    const ratio = window.devicePixelRatio || 1;
    const width = level.clientWidth, height = level.clientHeight, gap = 6;
    if (samples) {
      let sum = 0;
      for (const s of samples) sum += s * s;
      levels.push(Math.min(1, Math.sqrt(Math.sqrt(sum / samples.length)) * 1.8));
    }
    const count = Math.floor(width / gap);
    while (levels.length > count) levels.shift();
    level.width = width * ratio; level.height = height * ratio;
    const ctx = level.getContext('2d');
    ctx.scale(ratio, ratio);
    ctx.fillStyle = '#18214a';
    for (let i = 0; i < count; i++) {
      const loud = levels[levels.length - count + i] || 0;
      const bar = Math.max(3, loud * height);
      ctx.globalAlpha = loud ? 1 : 0.35;
      ctx.fillRect(i * gap + 1, (height - bar) / 2, 3, bar);
    }
  }
  window.addEventListener('resize', () => drawLevel());
  drawLevel();

  function connect() {
    ws = new WebSocket(wsUrl);
    ws.onopen = () => {
      showStatus(live ? 'live' : 'ok', live ? 'Listening' : 'Connected to your PC');
    };
    ws.onclose = () => {
      if (inSetup) endSetup('The connection dropped. Please try again.');
      showStatus('', 'Reconnecting');
      setTimeout(connect, 1500);
    };
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === 'connected' && msg.specialty) spec.value = msg.specialty;
      if (msg.type === 'connected') { hasSetup = msg.voice_setup; showFilter(msg.filter); }
      if (msg.type === 'filter_updated') showFilter(msg.filter);
      if (msg.type === 'setup_steps') { steps = msg.steps; step = 0; showStep(); }
      if (msg.type === 'setup_failed') endSetup(msg.message);
      if (msg.type === 'setup_done') {
        hasSetup = true; showFilter(true);
        endSetup('Voice setup finished. The noise filter is on.');
        setupList.innerHTML = 'I understood ' + msg.understood + '% of the words.' + msg.phrases.map(p => '<br/>• ' + escapeHtml(p.heard)).join('');
      }
      if (msg.type === 'correction') {
        addNotice(msg.ok ? 'Corrected to: ' + msg.word : msg.message);
      }
      if (msg.type === 'ignored') {
        const last = feed.lastElementChild;
        if (last && last.dataset.ignored) return;
        addNotice('Ignored a sound (' + msg.reason + '). If that was you, say it again louder.');
        feed.lastElementChild.dataset.ignored = '1';
      }
      if (msg.type === 'status') {
        if (msg.state === 'listening') showStatus('live', 'Listening');
        else if (msg.state === 'transcribing') showStatus('live', 'Transcribing');
        else showStatus('ok', 'Connected to your PC');
      }
      if (msg.type === 'transcript' && msg.formatted) {
        const div = document.createElement('div');
        div.className = 'entry';
        const words = escapeHtml(msg.formatted).replace(/[[]unclear:[^\\]]*\\]/g, '<mark>$&</mark>');
        const said = msg.said ? `<div class="meta">You said: ${escapeHtml(msg.said)}</div>` : '';
        const untyped = msg.typed ? '' : '<div class="meta">Not typed: typing is paused on the PC</div>';
        div.innerHTML = `<div class="words">${words}</div>${said}${untyped}`;
        addToFeed(div);
      }
    };
  }
  connect();

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }

  spec.onchange = () => {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'set_specialty', specialty: spec.value }));
  };

  function sendCmd(action) {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'command', action }));
  }

  function downsampleTo16k(float32, inputRate) {
    if (inputRate === 16000) return float32;
    const ratio = inputRate / 16000;
    const outLen = Math.round(float32.length / ratio);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) out[i] = float32[Math.floor(i * ratio)];
    return out;
  }

  function floatToInt16(float32) {
    const buf = new Int16Array(float32.length);
    for (let i = 0; i < float32.length; i++) {
      const s = Math.max(-1, Math.min(1, float32[i]));
      buf[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return buf.buffer;
  }

  function showFilter(on) {
    filterOn = !!on;
    filterBtn.disabled = !hasSetup || live;
    setupBtn.disabled = live;
    filterBtn.textContent = 'Noise filter: ' + (filterOn ? 'on' : 'off');
  }

  filterBtn.onclick = () => {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'set_filter', on: !filterOn }));
  };

  // Automatic gain turns the room up whenever the speaker pauses, so it must be off
  // both while measuring loudness and while the loudness filter is in use
  async function openMic(steadyVolume, sending) {
    const audio = { channelCount: 1, echoCancellation: true, noiseSuppression: true };
    if (steadyVolume) audio.autoGainControl = false;
    stream = await navigator.mediaDevices.getUserMedia({ audio });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    source = audioCtx.createMediaStreamSource(stream);
    processor = audioCtx.createScriptProcessor(1024, 1, 1);
    processor.onaudioprocess = (ev) => {
      const samples = ev.inputBuffer.getChannelData(0);
      if (live) drawLevel(samples);
      if (!sending() || !ws || ws.readyState !== 1) return;
      ws.send(floatToInt16(downsampleTo16k(samples, audioCtx.sampleRate)));
    };
    source.connect(processor);
    processor.connect(audioCtx.destination);
  }

  async function closeMic() {
    if (!stream) return;
    processor.disconnect(); source.disconnect();
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    await audioCtx.close();
  }

  setupBtn.onclick = async () => {
    if (live || inSetup || !ws || ws.readyState !== 1) return;
    try {
      await openMic(true, () => inSetup);
    } catch (err) {
      subText.textContent = 'The microphone did not start: ' + err.message;
      return;
    }
    inSetup = true;
    setupList.textContent = '';
    setupClose.textContent = 'Cancel';
    setup.classList.add('open');
    ws.send(JSON.stringify({ type: 'setup_start' }));
  };

  function showStep() {
    const s = steps[step];
    const titles = { room: 'Listen to the room', say: 'Read this in your normal voice', quiet: 'Now say this one quietly' };
    setupCount.textContent = titles[s.kind] + ' (' + (step + 1) + ' of ' + steps.length + ')';
    setupText.className = s.kind === 'room' ? 'message' : '';
    setupText.textContent = s.text;
    setupTimer.className = s.kind === 'room' ? 'run' : '';
    setupNext.style.display = s.kind === 'room' ? 'none' : '';
    setupNext.disabled = true;
    setupNext.textContent = step === steps.length - 1 ? 'Finish' : 'Next';
    clearTimeout(stepTimer);
    stepTimer = s.kind === 'room' ? setTimeout(nextStep, 5500) : setTimeout(() => { setupNext.disabled = false; }, 1500);
  }

  async function nextStep() {
    if (!inSetup) return;
    if (step < steps.length - 1) {
      step += 1;
      ws.send(JSON.stringify({ type: 'setup_next' }));
      showStep();
      return;
    }
    setupNext.style.display = 'none';
    setupCount.textContent = '';
    setupText.className = 'message';
    setupText.textContent = 'Checking...';
    ws.send(JSON.stringify({ type: 'setup_finish' }));
    await closeMic();
  }
  setupNext.onclick = nextStep;

  function endSetup(message) {
    inSetup = false;
    clearTimeout(stepTimer);
    closeMic();
    setupCount.textContent = '';
    setupText.className = 'message';
    setupTimer.className = '';
    setupText.textContent = message;
    setupNext.style.display = 'none';
    setupClose.textContent = 'Close';
  }

  setupClose.onclick = () => {
    if (inSetup) { ws.send(JSON.stringify({ type: 'setup_cancel' })); endSetup(''); }
    setup.classList.remove('open');
  };

  micBtn.onclick = async () => {
    if (!live) {
      try {
        await openMic(filterOn, () => live);
      } catch (err) {
        subText.textContent = 'The microphone did not start: ' + err.message;
        return;
      }
      ws.send(JSON.stringify({ type: 'start', mode: 'continuous' }));
      live = true;
      showFilter(filterOn);
      micBtn.classList.add('live');
      micBtn.textContent = 'Stop dictating';
      subText.textContent = 'Say "correct word" to fix the last unclear word.';
    } else {
      live = false;
      await closeMic();
      showFilter(filterOn);
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'stop' }));
      micBtn.classList.remove('live');
      micBtn.textContent = 'Start dictating';
      subText.textContent = READY;
      levels.length = 0;
      drawLevel();
    }
  };
</script>
</body>
</html>
"""
