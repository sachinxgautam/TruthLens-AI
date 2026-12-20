"""Vercel Python Serverless health endpoint: GET /api/health."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.search_service import get_active_search_provider  # noqa: E402


def get_health_payload() -> dict[str, Any]:
    """Return non-sensitive service health & configured search provider label."""
    return {
        "status": "ok",
        "service": "TruthLens AI",
        "search_provider": get_active_search_provider(),
    }


class handler(BaseHTTPRequestHandler):
    """Vercel Python Serverless handler for /api/health."""

    def do_GET(self) -> None:  # noqa: N802
        encoded = json.dumps(get_health_payload()).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return
