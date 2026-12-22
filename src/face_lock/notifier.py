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

TELEGRAM_TOKEN_RE = re.compile(r"^\d+:[A-Za-z0-9_-]{20,}$")
TELEGRAM_BOT_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{5,64}$")

_TELEGRAM_URL_TOKEN_RE = re.compile(r"(api\.telegram\.org/bot)[^/\s\"'<>]+")
_BOT_TOKEN_PATTERN_RE = re.compile(r"\bbot\d{5,}:[A-Za-z0-9_-]+")

_REASON_CAPTIONS: dict[str, str] = {
    "intruder": "🔒 FaceLock: screen locked — unknown face detected.",
    "shoulder_surf": "🔒 FaceLock: screen locked — shoulder-surfing detected.",
    "walk_away": "🔒 FaceLock: screen locked — owner walked away.",
}


def is_valid_telegram_token(token: str) -> bool:
    """Validate Telegram bot token format strictly before interpolating into any URL."""
    return isinstance(token, str) and bool(TELEGRAM_TOKEN_RE.match(token.strip()))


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
        if not is_valid_telegram_token(self._token):
            raise ValueError("Invalid Telegram bot token format.")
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
        if not is_valid_telegram_token(self._token):
            return NotificationResult(sent=False, error="Invalid Telegram bot token format.")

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
        if not is_valid_telegram_token(self._token):
            return NotificationResult(sent=False, error="Invalid Telegram bot token format.")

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


def _telegram_get_json(
    url: str,
    *,
    token: str,
    timeout: float,
    opener: Callable[..., Any],
) -> tuple[int, dict[str, Any] | None, str]:
    """Perform a bounded GET against Telegram Bot API with strict token redaction."""
    req = urllib.request.Request(url, method="GET")
    try:
        with opener(req, timeout=timeout) as response:
            status = int(getattr(response, "status", 200))
            raw_body = response.read(65_536) if hasattr(response, "read") else b""
            parsed: dict[str, Any] | None = None
            if raw_body:
                try:
                    decoded = json.loads(raw_body.decode("utf-8", errors="replace"))
                    if isinstance(decoded, dict):
                        parsed = decoded
                except json.JSONDecodeError:
                    parsed = None
            return status, parsed, ""
    except urllib.error.HTTPError as exc:
        try:
            code = int(exc.code)
            detail = f"HTTP {code}: {exc.reason}"
        finally:
            exc.close()
        return code, None, redact_token(detail, token)
    except Exception as exc:
        return 0, None, redact_token(f"{type(exc).__name__}: {exc}", token)


def _format_chat_label(chat: dict[str, Any]) -> str:
    """Build a short, display-safe label from a Telegram chat object."""
    first = chat.get("first_name")
    username = chat.get("username")
    title = chat.get("title")
    raw = ""
    if isinstance(first, str) and first.strip():
        raw = first.strip()
    elif isinstance(username, str) and username.strip():
        raw = f"@{username.strip().lstrip('@')}"
    elif isinstance(title, str) and title.strip():
        raw = title.strip()
    # Strip control characters and cap length.
    cleaned = "".join(ch for ch in raw if ch >= " ")[:64].strip()
    return cleaned


def _extract_chat_from_updates(updates: list[Any]) -> tuple[str, str] | None:
    """Return the most recent ``(chat_id, chat_label)`` from ``getUpdates`` results.

    Prefers ``chat.type == "private"`` from ``message.chat``, falling back to
    ``my_chat_member.chat`` or ``edited_message.chat`` (and non-private chats last).
    """
    tiers: tuple[tuple[str, bool], ...] = (
        ("message", True),
        ("my_chat_member", True),
        ("edited_message", True),
        ("message", False),
        ("my_chat_member", False),
        ("edited_message", False),
    )
    for field_name, require_private in tiers:
        for update in reversed(updates):
            if not isinstance(update, dict):
                continue
            container = update.get(field_name)
            if not isinstance(container, dict):
                continue
            chat = container.get("chat")
            if not isinstance(chat, dict):
                continue
            chat_id = chat.get("id")
            if isinstance(chat_id, bool) or not isinstance(chat_id, int):
                continue
            if require_private and chat.get("type") != "private":
                continue
            return str(chat_id), _format_chat_label(chat)
    return None


def discover_telegram_chat(
    token: str,
    timeout: float = 8.0,
    *,
    urlopen: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Verify a Telegram bot token via ``getMe`` and discover the user's ``chat_id``.

    Never returns or logs the raw bot token or raw Telegram error payloads.
    """
    cleaned = token.strip() if isinstance(token, str) else ""
    if not is_valid_telegram_token(cleaned):
        return {
            "ok": False,
            "status": "invalid_token",
            "message": "Invalid Bot Token format. Paste the full token from @BotFather.",
        }

    opener = urllib.request.urlopen if urlopen is None else urlopen

    # Step 1: Verify bot token via getMe and extract validated @username.
    me_url = f"{TELEGRAM_API_BASE}/bot{cleaned}/getMe"
    me_status, me_data, me_err = _telegram_get_json(
        me_url, token=cleaned, timeout=timeout, opener=opener
    )
    if me_status in (401, 404):
        return {
            "ok": False,
            "status": "invalid_token",
            "message": "Telegram rejected this Bot Token. Double-check the token from @BotFather.",
        }
    if me_status == 0 or me_status >= 400:
        safe_err = redact_token(me_err or f"HTTP {me_status}", cleaned)
        logger.warning("Telegram getMe failed: %s", safe_err)
        return {
            "ok": False,
            "status": "error",
            "message": redact_token(f"Could not reach Telegram ({safe_err}).", cleaned),
        }
    if not isinstance(me_data, dict):
        return {
            "ok": False,
            "status": "error",
            "message": "Unexpected response from Telegram while verifying bot.",
        }
    if me_data.get("ok") is not True or not isinstance(me_data.get("result"), dict):
        if me_data.get("error_code") in (401, 404):
            return {
                "ok": False,
                "status": "invalid_token",
                "message": (
                    "Telegram rejected this Bot Token. Double-check the token from @BotFather."
                ),
            }
        return {
            "ok": False,
            "status": "error",
            "message": "Telegram could not verify this Bot Token.",
        }

    raw_username = me_data["result"].get("username")
    bot_username = (
        raw_username
        if isinstance(raw_username, str) and TELEGRAM_BOT_USERNAME_RE.match(raw_username)
        else ""
    )

    # Step 2: Check recent updates to find the user's chat ID.
    query = urllib.parse.urlencode(
        {
            "limit": 20,
            "allowed_updates": '["message","my_chat_member"]',
        }
    )
    updates_url = f"{TELEGRAM_API_BASE}/bot{cleaned}/getUpdates?{query}"
    upd_status, upd_data, upd_err = _telegram_get_json(
        updates_url, token=cleaned, timeout=timeout, opener=opener
    )
    if upd_status == 409 or (isinstance(upd_data, dict) and upd_data.get("error_code") == 409):
        return {
            "ok": False,
            "status": "webhook_conflict",
            "bot_username": bot_username,
            "message": "This bot has a webhook configured and cannot auto-detect chats.",
        }
    if upd_status in (401, 404):
        return {
            "ok": False,
            "status": "invalid_token",
            "message": "Telegram rejected this Bot Token. Double-check the token from @BotFather.",
        }
    if upd_status == 0 or upd_status >= 400:
        safe_err = redact_token(upd_err or f"HTTP {upd_status}", cleaned)
        logger.warning("Telegram getUpdates failed: %s", safe_err)
        return {
            "ok": False,
            "status": "error",
            "message": redact_token(f"Could not check Telegram messages ({safe_err}).", cleaned),
        }
    if (
        not isinstance(upd_data, dict)
        or upd_data.get("ok") is not True
        or not isinstance(upd_data.get("result"), list)
    ):
        return {
            "ok": False,
            "status": "error",
            "message": "Unexpected response from Telegram while checking messages.",
        }

    found = _extract_chat_from_updates(upd_data["result"])
    if found is None:
        return {
            "ok": True,
            "status": "waiting_for_message",
            "bot_username": bot_username,
            "message": "Open your bot in Telegram, tap Start, and send any message.",
        }

    chat_id, chat_label = found
    result: dict[str, Any] = {
        "ok": True,
        "status": "found",
        "bot_username": bot_username,
        "chat_id": chat_id,
    }
    if chat_label:
        result["chat_label"] = chat_label
    return result
