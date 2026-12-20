"""Vercel Python Serverless API endpoint: POST /api/verify."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.verify import (  # noqa: E402
    VerificationResult,
    verify_news_headline,
    verify_news_text,
    verify_news_url,
)

logger = logging.getLogger(__name__)

MAX_JSON_BODY_BYTES = 131_072  # 128 KB
MAX_URL_CHARS = 2048
MAX_HEADLINE_CHARS = 600
MAX_ARTICLE_CHARS = 50_000
RATE_LIMIT_WINDOW_SEC = 60.0
RATE_LIMIT_MAX_REQUESTS = 30

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(client_ip: str) -> bool:
    """Sliding-window per-IP rate limit inside warm serverless instances."""
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SEC
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[client_ip or "unknown"]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            return False
        bucket.append(now)
    return True


def _safe_http_url(raw_url: str) -> str:
    """Return URL only if it is HTTP/HTTPS; otherwise empty string."""
    val = (raw_url or "").strip()
    if not val:
        return ""
    try:
        scheme = (urlparse(val).scheme or "").lower()
    except ValueError:
        return ""
    return val if scheme in {"http", "https"} else ""


def serialize_verification_result(
    res: VerificationResult,
    *,
    mode: str = "url",
) -> dict[str, Any]:
    """Convert internal VerificationResult into a safe, public JSON payload."""
    ext = res.extracted_article
    extraction_failed_unverified = bool(
        ext is not None and not ext.is_success and not res.verification_completed
    )
    allow_manual_fallback = bool(
        extraction_failed_unverified
        and ext is not None
        and ext.fetch_status not in {"ssrf_blocked", "invalid_url"}
    )
    auto_verified_restricted = bool(
        ext is not None and not ext.is_success and res.verification_completed
    )
    excluded_total = getattr(res, "excluded_count", 0) or (
        res.irrelevant_count + res.insufficient_count + res.syndicated_collapsed_count
    )

    fallback_prompt = ""
    if allow_manual_fallback and ext is not None:
        fallback_prompt = ext.status_message
        if "paste the article text" not in fallback_prompt.lower():
            fallback_prompt = f"{fallback_prompt} Please paste the article text below."

    sources_out = [
        {
            "source_name": src.source_name,
            "headline": src.headline,
            "published_date": src.published_date or "Date unavailable",
            "url": _safe_http_url(src.url),
            "summary": src.summary,
            "stance": src.stance,
            "classification_label": src.classification_label,
            "is_conflict": bool(src.is_conflict),
            "is_direct_debunk": bool(src.is_direct_debunk),
        }
        for src in res.matching_sources
    ]

    return {
        "mode": mode,
        "status": res.status,
        "short_explanation": res.short_explanation,
        "verification_completed": bool(res.verification_completed),
        "extraction_failed": extraction_failed_unverified,
        "allow_manual_fallback": allow_manual_fallback,
        "fallback_message": fallback_prompt,
        "auto_verified_restricted": auto_verified_restricted,
        "search_error": res.search_error or "",
        "search_provider": res.search_provider,
        "counts": {
            "total_found": int(res.total_candidates_checked),
            "supporting": int(res.supporting_count),
            "contradicting": int(res.contradicting_count),
            "excluded": int(excluded_total),
            "irrelevant": int(res.irrelevant_count),
            "insufficient": int(res.insufficient_count),
            "duplicates_collapsed": int(res.syndicated_collapsed_count),
        },
        "sources": sources_out,
    }


def handle_verify_payload(
    payload: dict[str, Any],
    *,
    client_ip: str = "127.0.0.1",
) -> tuple[int, dict[str, Any]]:
    """Validate API input payload, invoke verification pipeline, and return (http_status, json_dict)."""
    if not isinstance(payload, dict):
        return 400, {"error": "Request body must be a JSON object."}

    if not _check_rate_limit(client_ip):
        return 429, {"error": "Too many verification requests. Please wait a minute and try again."}

    mode = str(payload.get("mode") or "").strip().lower()
    raw_value = payload.get("input")
    if mode not in {"url", "headline", "text"}:
        return 400, {"error": "Invalid verification mode. Expected 'url', 'headline', or 'text'."}

    if not isinstance(raw_value, str) or not raw_value.strip():
        msg_map = {
            "url": "Please paste a news article URL before verifying.",
            "headline": "Please enter a news headline before searching.",
            "text": "Please paste the article text before verifying.",
        }
        return 400, {"error": msg_map[mode]}

    cleaned = raw_value.strip()
    if mode == "url":
        if len(cleaned) > MAX_URL_CHARS:
            return 400, {"error": f"URL exceeds maximum length ({MAX_URL_CHARS} characters)."}
        res = verify_news_url(cleaned, resolve_links=True)
    elif mode == "headline":
        if len(cleaned) > MAX_HEADLINE_CHARS:
            return 400, {"error": f"Headline exceeds maximum length ({MAX_HEADLINE_CHARS} characters)."}
        res = verify_news_headline(cleaned, resolve_links=True)
    else:
        if len(cleaned) > MAX_ARTICLE_CHARS:
            return 400, {"error": f"Article text exceeds maximum length ({MAX_ARTICLE_CHARS:,} characters)."}
        res = verify_news_text(cleaned, resolve_links=True)

    return 200, serialize_verification_result(res, mode=mode)


def _allowed_origin(origin_header: str) -> str:
    configured = [
        o.strip().rstrip("/")
        for o in os.environ.get("ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    ]
    if origin_header and origin_header.rstrip("/") in configured:
        return origin_header.rstrip("/")
    return ""


class handler(BaseHTTPRequestHandler):
    """Vercel Python Serverless handler for /api/verify."""

    def _write_json(self, status_code: int, body: dict[str, Any], *, origin: str = "") -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Cache-Control", "no-store")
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
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self._write_json(
            405,
            {"error": "Method not allowed. Send POST JSON to /api/verify."},
            origin=self.headers.get("Origin", ""),
        )

    def do_POST(self) -> None:  # noqa: N802
        origin = self.headers.get("Origin", "")
        try:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype and ctype != "application/json":
                self._write_json(415, {"error": "Unsupported Media Type. Use application/json."}, origin=origin)
                return

            raw_len = self.headers.get("Content-Length") or "0"
            if not raw_len.isdigit():
                self._write_json(400, {"error": "Invalid Content-Length header."}, origin=origin)
                return
            length = int(raw_len)
            if length <= 0:
                self._write_json(400, {"error": "Empty request body."}, origin=origin)
                return
            if length > MAX_JSON_BODY_BYTES:
                self._write_json(413, {"error": "Request body too large (128 KB max)."}, origin=origin)
                return

            raw_bytes = self.rfile.read(length)
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._write_json(400, {"error": "Malformed JSON request body."}, origin=origin)
                return

            forwarded = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
            client_ip = forwarded or (self.client_address[0] if self.client_address else "unknown")
            status_code, response_body = handle_verify_payload(payload, client_ip=client_ip)
            self._write_json(status_code, response_body, origin=origin)
        except Exception as exc:
            logger.exception("Unhandled error in /api/verify: %s", type(exc).__name__)
            self._write_json(
                500,
                {"error": "Verification failed due to an unexpected internal error."},
                origin=origin,
            )

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return
