"""CLI entrypoint for MedDictate Windows background tray server."""

from __future__ import annotations

import argparse
import logging
import threading

import uvicorn

from .config import DEFAULT_MODEL, SPECIALTY_PROMPTS, Settings
from .pairing import PairingSession
from .server import DictationServer
from .tls_cert import ensure_local_tls_cert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MedDictate local medical AI dictation server")
    parser.add_argument("--port", type=int, default=8765, help="Local WebSocket/HTTPS port (default: 8765)")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model: phone-ai (iPhone Neural Engine), base.en, tiny.en, distil-small.en, small.en, medium.en, large-v3-turbo, sherpa-instant, or local CTranslate2 path",
    )
    parser.add_argument(
        "--specialty",
        default="general",
        choices=list(SPECIALTY_PROMPTS.keys()),
        help="Clinical specialty vocabulary profile",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--typing-mode", default="sendinput", choices=["sendinput", "clipboard"])
    parser.add_argument("--no-type", action="store_true", help="Log transcripts without typing at cursor")
    parser.add_argument("--no-tls", action="store_true", help="Use plain HTTP/WS instead of local HTTPS/WSS")
    parser.add_argument("--idle-timeout", type=int, default=900, help="Auto-disconnect phone after N idle seconds (default: 900 = 15 min, 0 = off)")
    parser.add_argument("--background", action="store_true", help="Start minimized in the Windows system tray")
    parser.add_argument("--headless", action="store_true", help="Run in terminal mode without system tray GUI")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()

    use_tls = not args.no_tls
    settings = Settings(
        port=args.port,
        model_name_or_path=args.model,
        specialty=args.specialty,
        device=args.device,
        typing_mode=args.typing_mode,
        auto_type_enabled=not args.no_type,
        idle_timeout_sec=args.idle_timeout,
    )
    pairing = PairingSession.create(port=settings.port, use_tls=use_tls)
    server = DictationServer(settings=settings, pairing=pairing)

    ssl_kwargs: dict = {}
    if use_tls:
        cert_path, key_path = ensure_local_tls_cert(pairing.host)
        ssl_kwargs = {"ssl_certfile": str(cert_path), "ssl_keyfile": str(key_path)}

    if args.headless:
        print("\n=== MedDictate Local Server (Headless) ===")
        print(f"Phone URL  : {pairing.phone_url}")
        print(f"Pairing QR :\n{pairing.to_ascii(for_camera=True)}")
        server.load_active_model()
        uvicorn.run(server.app, host=settings.host, port=settings.port, log_level="info", **ssl_kwargs)
        return

    uv_config = uvicorn.Config(
        server.app,
        host=settings.host,
        port=settings.port,
        log_level="warning",
        log_config=None,
        **ssl_kwargs,
    )
    uv_server = uvicorn.Server(uv_config)
    uv_server.install_signal_handlers = lambda: None
    threading.Thread(target=uv_server.run, daemon=True).start()

    from .tray_gui import MedDictateTrayApp

    def _stop_server() -> None:
        uv_server.should_exit = True

    gui = MedDictateTrayApp(
        settings=settings,
        pairing=pairing,
        server=server,
        on_quit=_stop_server,
        start_minimized=args.background,
    )
    gui.run()


if __name__ == "__main__":
    main()
