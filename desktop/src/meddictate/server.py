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
from typing import Callable

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from .asr_engine import LocalMedicalASR
from .config import PHONE_AI_MODEL_ID, SHERPA_MODEL_ID, SPECIALTY_PROMPTS, Settings
from .medical_formatter import MedicalFormatter
from .pairing import PairingSession
from .sherpa_engine import SherpaStreamingEngine
from .streaming import ContinuousSpeechChunker
from .typer_win import WindowsCursorTyper

logger = logging.getLogger(__name__)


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
        self.typer = typer or WindowsCursorTyper(mode=settings.typing_mode)
        self.on_event = on_event
        self.active_clients = 0
        self._recent_context = ""
        self.app = self._build_app()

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
        async def phone_live_page(token: str = Query(default="")) -> str:
            """One-tap continuous live dictation page for iPhone Safari or local browser."""
            active_token = token or self.pairing.token
            spec_options = "\n".join(
                f'        <option value="{name}"{" selected" if name == self.settings.specialty else ""}>{name.capitalize()}</option>'
                for name in SPECIALTY_PROMPTS
            )
            return (
                _PHONE_LIVE_HTML.replace("__TOKEN__", active_token).replace("__SPECIALTY_OPTIONS__", spec_options)
            )

        @app.websocket("/ws/dictate")
        async def ws_dictate(ws: WebSocket, token: str = Query(default="")) -> None:
            if token != self.pairing.token:
                await ws.close(code=4401, reason="Invalid pairing token")
                return

            await ws.accept()
            self.active_clients += 1
            self._emit({"type": "client_connected", "active_clients": self.active_clients})

            mode = "continuous"
            manual_buffer = bytearray()
            chunker = ContinuousSpeechChunker()
            phrase_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
            sherpa_session = None
            expect_capital = True

            async def _safe_send(payload: dict) -> None:
                try:
                    await ws.send_json(payload)
                except Exception:
                    pass

            async def _emit_instant_delta(delta) -> None:
                typed = False
                if delta.text and self.settings.auto_type_enabled:
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, self.typer.type_text, delta.text, True)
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
                await _safe_send({"type": "status", "state": "transcribing"})
                self._emit({"type": "status", "state": "transcribing"})

                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    None,
                    self.asr.transcribe_pcm16,
                    pcm_bytes,
                    self.settings.sample_rate,
                    self._recent_context,
                )

                nonlocal expect_capital
                formatted = self.formatter.format(
                    result.text,
                    strip_auto_trailing_period=(mode == "continuous"),
                    capitalize_start=expect_capital,
                )
                typed = False
                if formatted:
                    expect_capital = formatted[-1] in ".!?\n:"
                    self._recent_context = f"{self._recent_context} {formatted}"[-400:]
                    if self.settings.auto_type_enabled:
                        await loop.run_in_executor(None, self.typer.type_text, formatted, True)
                        typed = True

                payload = {
                    "type": "transcript",
                    "raw": result.text,
                    "formatted": formatted,
                    "typed": typed,
                    "duration_sec": round(result.duration_sec, 2),
                    "inference_ms": round(result.inference_ms, 1),
                }
                await _safe_send(payload)
                next_state = "listening" if mode == "continuous" else "idle"
                await _safe_send({"type": "status", "state": next_state})
                self._emit(payload)
                self._emit({"type": "status", "state": next_state})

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

            await _safe_send(
                {
                    "type": "connected",
                    "asr": self.active_asr_status,
                    "auto_type": self.settings.auto_type_enabled,
                    "specialty": self.settings.specialty,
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
                        if mode == "continuous" and self.is_sherpa_active:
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
                        chunker.reset()
                        if sherpa_session is not None:
                            sherpa_session.reset()
                        elif mode == "continuous" and self.is_sherpa_active:
                            sherpa_session = self.sherpa.create_session()
                        await _safe_send({"type": "status", "state": "listening"})
                        self._emit({"type": "status", "state": "listening"})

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
                        if self.settings.auto_type_enabled:
                            if action == "newline":
                                self.typer.type_text("\n", append_space=False)
                                expect_capital = True
                            elif action == "new_paragraph":
                                self.typer.type_text("\n\n", append_space=False)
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
                                await loop.run_in_executor(None, self.typer.type_text, formatted, True)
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
                # Wipe in-memory transcript context when the phone disconnects
                self._recent_context = ""
                self.active_clients = max(0, self.active_clients - 1)
                self._emit({"type": "client_disconnected", "active_clients": self.active_clients})

        return app


_PHONE_LIVE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no" />
  <title>MedDictate Live</title>
  <style>
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 1rem; background: #0f172a; color: #f8fafc; min-height: 100vh; display: flex; flex-direction: column; }
    .container { max-width: 520px; width: 100%; margin: 0 auto; display: flex; flex-direction: column; flex: 1; gap: 0.9rem; }
    .header { display: flex; justify-content: space-between; align-items: center; }
    .badge { display: inline-flex; align-items: center; gap: 0.45rem; background: #1e293b; padding: 0.45rem 0.85rem; border-radius: 999px; font-size: 0.85rem; font-weight: 600; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: #f59e0b; }
    .dot.ok { background: #22c55e; }
    .dot.live { background: #ef4444; box-shadow: 0 0 10px #ef4444; }
    select { background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 10px; padding: 0.45rem 0.7rem; font-size: 0.9rem; }
    .feed { flex: 1; background: #0b1220; border: 1px solid #1e293b; border-radius: 16px; padding: 1rem; overflow-y: auto; min-height: 190px; max-height: 44vh; display: flex; flex-direction: column; gap: 0.6rem; }
    .entry { background: #1e293b; border-radius: 12px; padding: 0.75rem 0.9rem; font-size: 1rem; line-height: 1.45; }
    .meta { font-size: 0.75rem; color: #94a3b8; margin-top: 0.25rem; display: flex; justify-content: space-between; }
    .hint { color: #64748b; font-size: 0.92rem; text-align: center; margin: auto; }
    .quick { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
    .quick button { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 12px; padding: 0.7rem; font-size: 0.92rem; font-weight: 600; cursor: pointer; }
    .mic-wrap { display: flex; flex-direction: column; align-items: center; gap: 0.6rem; padding: 0.6rem 0 0.8rem; }
    #micBtn { width: 112px; height: 112px; border-radius: 50%; border: none; background: #0ea5e9; color: white; font-size: 1rem; font-weight: 700; cursor: pointer; box-shadow: 0 0 0 10px rgba(14,165,233,0.18); transition: transform 0.1s, background 0.15s; }
    #micBtn.live { background: #ef4444; box-shadow: 0 0 0 14px rgba(239,68,68,0.28); }
    .sub { color: #94a3b8; font-size: 0.85rem; text-align: center; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="badge"><span class="dot" id="dot"></span><span id="statusText">Connecting...</span></div>
      <select id="spec">
__SPECIALTY_OPTIONS__
      </select>
    </div>

    <div class="feed" id="feed">
      <div class="hint" id="hint">Tap <b>LIVE</b> once and start speaking naturally.<br/>MedDictate types on your PC as you talk — no need to press stop.</div>
    </div>

    <div class="quick">
      <button onclick="sendCmd('newline')">↵ New Line</button>
      <button onclick="sendCmd('new_paragraph')">¶ Paragraph</button>
    </div>

    <div class="mic-wrap">
      <button id="micBtn">START<br/>LIVE</button>
      <div class="sub" id="subText">Tap once to start continuous dictation</div>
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

  let ws, live = false, audioCtx, processor, source, stream;

  function connect() {
    ws = new WebSocket(wsUrl);
    ws.onopen = () => {
      dot.className = 'dot ok';
      statusText.textContent = 'Connected to PC';
    };
    ws.onclose = () => {
      dot.className = 'dot';
      statusText.textContent = 'Reconnecting...';
      setTimeout(connect, 1500);
    };
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === 'connected' && msg.specialty) spec.value = msg.specialty;
      if (msg.type === 'status') {
        if (msg.state === 'listening') { dot.className = 'dot live'; statusText.textContent = 'Listening live...'; }
        else if (msg.state === 'transcribing') { dot.className = 'dot live'; statusText.textContent = 'Typing on PC...'; }
        else { dot.className = 'dot ok'; statusText.textContent = 'Connected to PC'; }
      }
      if (msg.type === 'transcript' && msg.formatted) {
        if (hint) hint.remove();
        const div = document.createElement('div');
        div.className = 'entry';
        div.innerHTML = `<div>${escapeHtml(msg.formatted)}</div><div class="meta"><span>${msg.typed ? 'Typed on PC' : 'Logged'}</span><span>${Math.round(msg.inference_ms)} ms</span></div>`;
        feed.prepend(div);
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

  micBtn.onclick = async () => {
    if (!live) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      } catch (err) {
        subText.textContent = 'Mic error: ' + err.message;
        return;
      }
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      source = audioCtx.createMediaStreamSource(stream);
      processor = audioCtx.createScriptProcessor(2048, 1, 1);
      ws.send(JSON.stringify({ type: 'start', mode: 'continuous' }));
      processor.onaudioprocess = (ev) => {
        if (!live || !ws || ws.readyState !== 1) return;
        const down = downsampleTo16k(ev.inputBuffer.getChannelData(0), audioCtx.sampleRate);
        ws.send(floatToInt16(down));
      };
      source.connect(processor);
      processor.connect(audioCtx.destination);
      live = true;
      micBtn.classList.add('live');
      micBtn.innerHTML = 'LIVE<br/>(TAP STOP)';
      subText.textContent = 'Speak naturally — typing live on your PC as you pause';
    } else {
      live = false;
      processor.disconnect(); source.disconnect();
      stream.getTracks().forEach(t => t.stop());
      await audioCtx.close();
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'stop' }));
      micBtn.classList.remove('live');
      micBtn.innerHTML = 'START<br/>LIVE';
      subText.textContent = 'Tap once to start continuous dictation';
    }
  };
</script>
</body>
</html>
"""
