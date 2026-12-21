"""Stdlib-only Telegram notification client with strict bot-token redaction."""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"

_TELEGRAM_URL_TOKEN_RE = re.compile(r"(api\.telegram\.org/bot)[^/\s\"'<>]+")
_BOT_TOKEN_PATTERN_RE = re.compile(r"\bbot\d{5,}:[A-Za-z0-9_-]+")

_REASON_CAPTIONS: dict[str, str] = {
    "intruder": "🔒 FaceLock: screen locked — unknown face detected.",
    "shoulder_surf": "🔒 FaceLock: screen locked — shoulder-surfing detected.",
    "walk_away": "🔒 FaceLock: screen locked — owner walked away.",
}


def redact_token(text: str, token: str = "") -> str:
    """Strip any Telegram bot token (raw, URL-encoded, or URL-embedded) from ``text``."""
    sanitized = str(text)
    if token:
        sanitized = sanitized.replace(f"bot{token}", "bot[REDACTED]")
        sanitized = sanitized.replace(token, "[REDACTED]")
        quoted = urllib.parse.quote(token, safe="")
        if quoted and quoted != token:
            sanitized = sanitized.replace(f"bot{quoted}", "bot[REDACTED]")
            sanitized = sanitized.replace(quoted, "[REDACTED]")
    sanitized = _TELEGRAM_URL_TOKEN_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _BOT_TOKEN_PATTERN_RE.sub("bot[REDACTED]", sanitized)
    return sanitized


@dataclass(frozen=True)
class NotificationResult:
    """Outcome of a Telegram API request (with any bot token redacted from ``error``)."""

    sent: bool
    error: str = ""


class TelegramNotifier:
    """Sends intruder photo alerts and test alerts via Telegram Bot API using stdlib ``urllib``."""

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        timeout: float = 15.0,
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self._token = token.strip()
        self._chat_id = chat_id.strip()
        self._timeout = timeout
        self._urlopen = urllib.request.urlopen if urlopen is None else urlopen

    def __repr__(self) -> str:
        configured = self.is_configured
        return f"TelegramNotifier(configured={configured}, chat_id={self._chat_id!r})"

    @property
    def is_configured(self) -> bool:
        return bool(self._token and self._chat_id)

    def _build_url(self, method: str) -> str:
        return f"{TELEGRAM_API_BASE}/bot{self._token}/{method}"

    def _execute(self, req: urllib.request.Request) -> NotificationResult:
        try:
            with self._urlopen(req, timeout=self._timeout) as response:
                status = getattr(response, "status", 200)
                raw_body = response.read(65_536) if hasattr(response, "read") else b""
                if status >= 400:
                    msg = redact_token(f"Telegram API returned HTTP {status}", self._token)
                    logger.warning("Telegram notification failed: %s", msg)
                    return NotificationResult(sent=False, error=msg)
                if raw_body:
                    try:
                        parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
                        if isinstance(parsed, dict) and parsed.get("ok") is False:
                            desc = parsed.get("description", "unknown API error")
                            msg = redact_token(f"Telegram API error: {desc}", self._token)
                            logger.warning("Telegram notification rejected: %s", msg)
                            return NotificationResult(sent=False, error=msg)
                    except json.JSONDecodeError:
                        pass
                return NotificationResult(sent=True)
        except urllib.error.HTTPError as exc:
            try:
                detail = f"HTTP {exc.code}: {exc.reason} ({exc.geturl() or ''})"
            finally:
                exc.close()
            msg = redact_token(detail, self._token)
            logger.warning("Telegram HTTP error: %s", msg)
            return NotificationResult(sent=False, error=msg)
        except Exception as exc:
            msg = redact_token(f"{type(exc).__name__}: {exc}", self._token)
            logger.warning("Telegram request failed: %s", msg)
            return NotificationResult(sent=False, error=msg)

    def send_intruder_alert(self, snap_path: Path, reason: str = "intruder") -> NotificationResult:
        """Send an intruder JPEG snapshot to Telegram. Never leaks the bot token on error."""
        if not self.is_configured:
            return NotificationResult(sent=False, error="Telegram credentials not configured.")

        try:
            photo_data = Path(snap_path).read_bytes()
        except OSError as exc:
            msg = redact_token(f"Failed to read snapshot {snap_path}: {exc}", self._token)
            logger.warning("Telegram snapshot read failed: %s", msg)
            return NotificationResult(sent=False, error=msg)

        caption = _REASON_CAPTIONS.get(
            reason,
            f"🔒 FaceLock: screen locked — {reason}.",
        )
        boundary = f"FaceLockBoundary{uuid.uuid4().hex}".encode("ascii")
        body = (
            b"--" + boundary + b"\r\n"
            b'Content-Disposition: form-data; name="chat_id"\r\n\r\n'
            + self._chat_id.encode("utf-8")
            + b"\r\n"
            b"--" + boundary + b"\r\n"
            b'Content-Disposition: form-data; name="caption"\r\n\r\n'
            + caption.encode("utf-8")
            + b"\r\n"
            b"--" + boundary + b"\r\n"
            b'Content-Disposition: form-data; name="photo"; filename="intruder.jpg"\r\n'
            b"Content-Type: image/jpeg\r\n\r\n"
            + photo_data
            + b"\r\n"
            b"--" + boundary + b"--\r\n"
        )
        req = urllib.request.Request(
            self._build_url("sendPhoto"),
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary.decode('ascii')}"},
            method="POST",
        )
        return self._execute(req)

    def send_test_alert(self) -> NotificationResult:
        """Send a text test alert to verify Telegram bot credentials (used by CLI & M3 UI)."""
        if not self.is_configured:
            return NotificationResult(sent=False, error="Telegram credentials not configured.")

        payload = urllib.parse.urlencode(
            {
                "chat_id": self._chat_id,
                "text": (
                    "✅ FaceLock test alert: Telegram notifications are configured and working."
                ),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self._build_url("sendMessage"),
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        return self._execute(req)
