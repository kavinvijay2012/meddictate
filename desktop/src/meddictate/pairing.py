"""Local-network pairing token and QR code generation for iPhone pairing."""

from __future__ import annotations

import io
import json
import secrets
import socket
from dataclasses import dataclass

import qrcode
from PIL import Image


def detect_local_ip() -> str:
    """Return this PC's LAN IPv4 address reachable from the iPhone on the same Wi-Fi."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@dataclass
class PairingSession:
    host: str
    port: int
    token: str
    use_tls: bool = True

    @classmethod
    def create(cls, port: int = 8765, use_tls: bool = True) -> "PairingSession":
        return cls(
            host=detect_local_ip(),
            port=port,
            token=secrets.token_urlsafe(24),
            use_tls=use_tls,
        )

    @property
    def http_scheme(self) -> str:
        return "https" if self.use_tls else "http"

    @property
    def ws_scheme(self) -> str:
        return "wss" if self.use_tls else "ws"

    @property
    def phone_url(self) -> str:
        """Direct URL you can scan with your iPhone Camera app for instant 1-tap live dictation."""
        return f"{self.http_scheme}://{self.host}:{self.port}/phone?token={self.token}"

    @property
    def ws_url(self) -> str:
        return f"{self.ws_scheme}://{self.host}:{self.port}/ws/dictate?token={self.token}"

    @property
    def pairing_uri(self) -> str:
        """Compact JSON payload scanned by the native iOS Swift app."""
        return json.dumps(
            {
                "app": "meddictate",
                "v": 1,
                "host": self.host,
                "port": self.port,
                "token": self.token,
                "tls": self.use_tls,
            },
            separators=(",", ":"),
        )

    def to_pil_image(self, box_size: int = 7, for_camera: bool = True) -> Image.Image:
        """Generate QR image. By default encodes phone_url so iPhone Camera opens it immediately."""
        data = self.phone_url if for_camera else self.pairing_uri
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=box_size,
            border=2,
        )
        qr.add_data(data)
        qr.make(fit=True)
        return qr.make_image(fill_color="black", back_color="white").convert("RGB")

    def to_ascii(self, for_camera: bool = True) -> str:
        data = self.phone_url if for_camera else self.pairing_uri
        qr = qrcode.QRCode(border=1)
        qr.add_data(data)
        qr.make(fit=True)
        buf = io.StringIO()
        qr.print_ascii(out=buf, invert=True)
        return buf.getvalue()
