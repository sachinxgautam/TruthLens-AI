"""
Local production web server for TruthLens AI (mirrors Vercel deployment).

Serves static assets in `public/` alongside `/api/verify` and `/api/health`
on http://localhost:8000 (or $PORT).
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT_DIR / "public"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.health import get_health_payload  # noqa: E402
from api.verify import (  # noqa: E402
    MAX_JSON_BODY_BYTES,
    RATE_LIMIT_WINDOW_SEC,
    _allowed_origin,
    handle_verify_payload,
)

logger = logging.getLogger(__name__)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    ),
}


class TruthLensWebHandler(BaseHTTPRequestHandler):
    """Combined static + /api router mirroring Vercel production behavior."""

    def _send_json(self, status_code: int, body: dict[str, Any], *, origin: str = "") -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        allowed = _allowed_origin(origin)
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Vary", "Origin")
        if status_code == 429:
            self.send_header("Retry-After", str(int(RATE_LIMIT_WINDOW_SEC)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_OPTIONS(self) -> None:  # noqa: N802
        origin = self.headers.get("Origin", "")
        allowed = _allowed_origin(origin)
        self.send_response(204 if allowed else 403)
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        origin = self.headers.get("Origin", "")
        if path == "/api/health":
            self._send_json(200, get_health_payload(), origin=origin)
            return
        if path == "/api/verify":
            self._send_json(405, {"error": "Method not allowed. Send POST JSON to /api/verify."}, origin=origin)
            return

        rel_path = "index.html" if path in ("/", "") else path.lstrip("/")
        candidate = (PUBLIC_DIR / rel_path).resolve()
        if not str(candidate).startswith(str(PUBLIC_DIR.resolve())) or not candidate.is_file():
            candidate = PUBLIC_DIR / "index.html"

        body = candidate.read_bytes()
        ctype, _ = mimetypes.guess_type(str(candidate))
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        origin = self.headers.get("Origin", "")
        if path != "/api/verify":
            self._send_json(404, {"error": "Endpoint not found."}, origin=origin)
            return

        try:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype and ctype != "application/json":
                self._send_json(415, {"error": "Unsupported Media Type. Use application/json."}, origin=origin)
                return
            raw_len = self.headers.get("Content-Length") or "0"
            if not raw_len.isdigit():
                self._send_json(400, {"error": "Invalid Content-Length header."}, origin=origin)
                return
            length = int(raw_len)
            if length <= 0:
                self._send_json(400, {"error": "Empty request body."}, origin=origin)
                return
            if length > MAX_JSON_BODY_BYTES:
                self._send_json(413, {"error": "Request body too large (128 KB max)."}, origin=origin)
                return

            raw_bytes = self.rfile.read(length)
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Malformed JSON request body."}, origin=origin)
                return

            forwarded = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
            client_ip = forwarded or (self.client_address[0] if self.client_address else "unknown")
            status_code, response_body = handle_verify_payload(payload, client_ip=client_ip)
            self._send_json(status_code, response_body, origin=origin)
        except Exception as exc:
            logger.exception("Unhandled error in /api/verify: %s", type(exc).__name__)
            self._send_json(500, {"error": "Verification failed due to an unexpected internal error."}, origin=origin)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), TruthLensWebHandler)
    print(f"TruthLens AI web app running at http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
