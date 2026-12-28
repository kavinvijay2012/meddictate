"""CLI entrypoint for MedDictate Windows background tray server."""

from __future__ import annotations

import argparse
import logging
import socket
import sys
import threading

import uvicorn

from . import hardware, preferences
from .config import DEFAULT_MODEL, SPECIALTY_PROMPTS, Settings
from .pairing import PairingSession
from .server import DictationServer
from .tls_cert import ensure_local_tls_cert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MedDictate local medical AI dictation server")
    parser.add_argument("--port", type=int, default=8765, help="Local WebSocket/HTTPS port (default: 8765)")
    parser.add_argument(
        "--model",
        default=None,
        help="Model (default: the last one chosen, else cohere-nano): cohere-nano, parakeet-v2, phone-ai (iPhone Neural Engine), base.en, tiny.en, distil-small.en, small.en, medium.en, large-v3-turbo, sherpa-instant, or local CTranslate2 path",
    )
    parser.add_argument(
        "--specialty",
        default=None,
        choices=list(SPECIALTY_PROMPTS.keys()),
        help="Clinical specialty vocabulary profile (default: the last one chosen)",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu", "cuda"],
                        help="Where the models run (default: auto = whichever is faster in a one-time speed test)")
    parser.add_argument("--retest-speed", action="store_true", help="Compare the processor and graphics card again")
    parser.add_argument("--typing-mode", default="sendinput", choices=["sendinput", "clipboard"])
    parser.add_argument("--no-type", action="store_true", help="Log transcripts without typing at cursor")
    parser.add_argument("--no-tls", action="store_true", help="Use plain HTTP/WS instead of local HTTPS/WSS")
    parser.add_argument("--idle-timeout", type=int, default=900, help="Auto-disconnect phone after N idle seconds (default: 900 = 15 min, 0 = off)")
    parser.add_argument("--background", action="store_true", help="Start minimized in the Windows system tray")
    parser.add_argument("--no-auto-grammar", action="store_true", help="Type exactly what was heard, without grammar fixes")
    parser.add_argument("--headless", action="store_true", help="Run in terminal mode without system tray GUI")
    return parser.parse_args()


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def _exit_port_in_use(port: int, headless: bool) -> None:
    """Stop here: a second copy would show a QR code that the first copy rejects."""
    message = (
        f"MedDictate can't start because port {port} is already in use.\n\n"
        "Another copy of MedDictate is probably running. Right-click its icon in the "
        "system tray, choose Quit MedDictate, then open MedDictate again."
    )
    if not headless:
        import tkinter
        from tkinter import messagebox

        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror("MedDictate is already running", message, parent=root)
        root.destroy()
    sys.exit(message)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()

    use_tls = not args.no_tls
    saved = preferences.load()
    settings = Settings(
        port=args.port,
        model_name_or_path=args.model or saved.get("model", DEFAULT_MODEL),
        specialty=args.specialty or saved.get("specialty", "general"),
        device=args.device,
        typing_mode=args.typing_mode,
        auto_type_enabled=not args.no_type,
        idle_timeout_sec=args.idle_timeout,
        auto_clean=saved.get("auto_grammar", True) and not args.no_auto_grammar,
        mark_unclear=saved.get("mark_unclear", True),
    )
    if not port_is_free(settings.host, settings.port):
        _exit_port_in_use(settings.port, args.headless)

    if args.retest_speed:
        hardware.forget_results()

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
        print("\n".join(server.speed_notes()))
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
