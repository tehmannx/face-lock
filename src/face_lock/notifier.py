"""Stdlib-only Telegram notification client with strict bot-token redaction and i18n."""

from __future__ import annotations

import json
import logging
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from face_lock.i18n import normalize_language, translate

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"

TELEGRAM_TOKEN_RE = re.compile(r"\A\d+:[A-Za-z0-9_-]{20,}\Z")
TELEGRAM_BOT_USERNAME_RE = re.compile(r"\A[A-Za-z0-9_]{5,64}\Z")

_TELEGRAM_URL_TOKEN_RE = re.compile(r"(api\.telegram\.org/bot)[^/\s\"'<>]+")
_BOT_TOKEN_PATTERN_RE = re.compile(r"\bbot\d{5,}:[A-Za-z0-9_-]+")

_REASON_CAPTION_KEYS: dict[str, str] = {
    "intruder": "tg.caption_intruder",
    "shoulder_surf": "tg.caption_shoulder_surf",
    "walk_away": "tg.caption_walk_away",
}

_ERROR_CODE_KEYS: dict[str, str] = {
    "timeout": "tg.err_timeout",
    "network": "tg.err_network",
    "invalid_token": "tg.err_invalid_token",
    "webhook_conflict": "tg.err_webhook_conflict",
    "missing_token": "tg.err_missing_token",
    "missing_creds": "tg.err_missing_creds",
    "api_error": "tg.err_api",
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP 3xx redirects so Telegram API calls fail closed."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


_NO_REDIRECT_OPENER: urllib.request.OpenerDirector = urllib.request.build_opener(
    _NoRedirectHandler()
)


def _no_redirect_urlopen(
    req: urllib.request.Request | str,
    timeout: float = 15.0,
) -> Any:
    """Open a Telegram API request using the no-redirect opener."""
    return _NO_REDIRECT_OPENER.open(req, timeout=timeout)


def is_valid_telegram_token(token: str) -> bool:
    """Validate Telegram bot token format strictly before interpolating into any URL."""
    return isinstance(token, str) and bool(TELEGRAM_TOKEN_RE.fullmatch(token.strip()))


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


def _classify_exception(exc: BaseException) -> str:
    """Map a network/socket exception into a clean structured ``error_code``."""
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "timeout"
        if "timed out" in str(reason).lower() or "timeout" in str(reason).lower():
            return "timeout"
        return "network"
    if "timed out" in str(exc).lower() or "timeout" in str(exc).lower():
        return "timeout"
    return "network"


def _localized_error(error_code: str, lang: str) -> str:
    key = _ERROR_CODE_KEYS.get(error_code, "tg.err_api")
    return translate(key, lang=lang)


@dataclass(frozen=True)
class NotificationResult:
    """Outcome of a Telegram API request (with human-friendly, token-free ``error``)."""

    sent: bool
    error: str = ""
    error_code: str = ""


class TelegramNotifier:
    """Sends intruder photo alerts and test alerts via Telegram Bot API using stdlib ``urllib``."""

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        timeout: float = 15.0,
        language: str = "en",
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self._token = token.strip()
        self._chat_id = chat_id.strip()
        self._timeout = timeout
        self._language = normalize_language(language)
        self._urlopen = _no_redirect_urlopen if urlopen is None else urlopen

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

    def _execute(self, req: urllib.request.Request, *, lang: str) -> NotificationResult:
        try:
            with self._urlopen(req, timeout=self._timeout) as response:
                status = int(getattr(response, "status", 200))
                raw_body = response.read(65_536) if hasattr(response, "read") else b""
                if status in (401, 404):
                    logger.warning(
                        "Telegram notification rejected: %s",
                        redact_token(f"HTTP {status}", self._token),
                    )
                    return NotificationResult(
                        sent=False,
                        error=_localized_error("invalid_token", lang),
                        error_code="invalid_token",
                    )
                if status >= 400:
                    logger.warning(
                        "Telegram notification failed: %s",
                        redact_token(f"Telegram API returned HTTP {status}", self._token),
                    )
                    return NotificationResult(
                        sent=False,
                        error=_localized_error("api_error", lang),
                        error_code="api_error",
                    )
                if raw_body:
                    try:
                        parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
                        if isinstance(parsed, dict) and parsed.get("ok") is False:
                            desc = parsed.get("description", "unknown API error")
                            logger.warning(
                                "Telegram notification rejected: %s",
                                redact_token(f"Telegram API error: {desc}", self._token),
                            )
                            err_code = (
                                "invalid_token"
                                if parsed.get("error_code") in (401, 404)
                                else "api_error"
                            )
                            return NotificationResult(
                                sent=False,
                                error=_localized_error(err_code, lang),
                                error_code=err_code,
                            )
                    except json.JSONDecodeError:
                        pass
                return NotificationResult(sent=True)
        except urllib.error.HTTPError as exc:
            try:
                code = int(exc.code)
                detail = f"HTTP {code}: {exc.reason} ({exc.geturl() or ''})"
            finally:
                exc.close()
            logger.warning("Telegram HTTP error: %s", redact_token(detail, self._token))
            err_code = "invalid_token" if code in (401, 404) else "api_error"
            return NotificationResult(
                sent=False,
                error=_localized_error(err_code, lang),
                error_code=err_code,
            )
        except Exception as exc:
            logger.warning(
                "Telegram request failed: %s",
                redact_token(f"{type(exc).__name__}: {exc}", self._token),
            )
            err_code = _classify_exception(exc)
            return NotificationResult(
                sent=False,
                error=_localized_error(err_code, lang),
                error_code=err_code,
            )

    def send_intruder_alert(
        self,
        snap_path: Path,
        reason: str = "intruder",
        *,
        language: str | None = None,
    ) -> NotificationResult:
        """Send an intruder JPEG snapshot to Telegram. Never leaks the bot token on error."""
        lang = normalize_language(language) if language is not None else self._language
        if not self.is_configured:
            return NotificationResult(
                sent=False,
                error=_localized_error("missing_creds", lang),
                error_code="missing_creds",
            )
        if not is_valid_telegram_token(self._token):
            return NotificationResult(
                sent=False,
                error=_localized_error("invalid_token", lang),
                error_code="invalid_token",
            )

        try:
            photo_data = Path(snap_path).read_bytes()
        except OSError as exc:
            msg = redact_token(f"Failed to read snapshot {snap_path}: {exc}", self._token)
            logger.warning("Telegram snapshot read failed: %s", msg)
            return NotificationResult(sent=False, error=msg, error_code="api_error")

        caption_key = _REASON_CAPTION_KEYS.get(reason)
        if caption_key is not None:
            caption = translate(caption_key, lang=lang)
        else:
            caption = translate("tg.caption_generic", lang=lang, reason=reason)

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
        return self._execute(req, lang=lang)

    def send_test_alert(self, *, language: str | None = None) -> NotificationResult:
        """Send a localized test alert to verify Telegram bot credentials."""
        lang = normalize_language(language) if language is not None else self._language
        if not self.is_configured:
            return NotificationResult(
                sent=False,
                error=_localized_error("missing_creds", lang),
                error_code="missing_creds",
            )
        if not is_valid_telegram_token(self._token):
            return NotificationResult(
                sent=False,
                error=_localized_error("invalid_token", lang),
                error_code="invalid_token",
            )

        payload = urllib.parse.urlencode(
            {
                "chat_id": self._chat_id,
                "text": translate("tg.test_message", lang=lang),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self._build_url("sendMessage"),
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        return self._execute(req, lang=lang)


def _telegram_get_json_once(
    url: str,
    *,
    token: str,
    timeout: float,
    opener: Callable[..., Any],
) -> tuple[int, dict[str, Any] | None, str, str]:
    """Perform one bounded GET against Telegram Bot API with strict token redaction.

    Returns ``(http_status, parsed_dict, error_code, redacted_log_detail)``.
    """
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
            return status, parsed, "", ""
    except urllib.error.HTTPError as exc:
        try:
            code = int(exc.code)
            detail = f"HTTP {code}: {exc.reason}"
        finally:
            exc.close()
        return code, None, "api_error", redact_token(detail, token)
    except Exception as exc:
        err_code = _classify_exception(exc)
        return 0, None, err_code, redact_token(f"{type(exc).__name__}: {exc}", token)


def _telegram_get_json_with_retry(
    url: str,
    *,
    token: str,
    timeout: float,
    opener: Callable[..., Any],
    retry_backoff: float,
    sleep_fn: Callable[[float], None],
) -> tuple[int, dict[str, Any] | None, str, str]:
    """Perform a bounded GET with 1 automatic retry on transient timeout/network error."""
    status, data, err_code, detail = _telegram_get_json_once(
        url, token=token, timeout=timeout, opener=opener
    )
    if status == 0 and err_code in ("timeout", "network"):
        if retry_backoff > 0:
            sleep_fn(retry_backoff)
        status, data, err_code, detail = _telegram_get_json_once(
            url, token=token, timeout=timeout, opener=opener
        )
    return status, data, err_code, detail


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
    timeout: float = 10.0,
    *,
    language: str = "en",
    retry_backoff: float = 0.4,
    sleep: Callable[[float], None] | None = None,
    urlopen: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Verify a Telegram bot token via ``getMe`` and discover the user's ``chat_id``.

    Performs 1 automatic retry on transient timeout/network failure, uses bounded
    ``65_536`` byte reads, closes ``HTTPError`` objects cleanly, and returns human-friendly
    localized messages with zero raw Python exceptions or bot tokens.
    """
    lang = normalize_language(language)
    cleaned = token.strip() if isinstance(token, str) else ""
    if not is_valid_telegram_token(cleaned):
        return {
            "ok": False,
            "status": "invalid_token",
            "error_code": "invalid_token",
            "message": _localized_error("invalid_token", lang),
        }

    opener = _no_redirect_urlopen if urlopen is None else urlopen
    sleep_fn = time.sleep if sleep is None else sleep

    # Step 1: Verify bot token via getMe and extract validated @username.
    me_url = f"{TELEGRAM_API_BASE}/bot{cleaned}/getMe"
    me_status, me_data, me_err_code, me_detail = _telegram_get_json_with_retry(
        me_url,
        token=cleaned,
        timeout=timeout,
        opener=opener,
        retry_backoff=retry_backoff,
        sleep_fn=sleep_fn,
    )
    if me_status in (401, 404):
        return {
            "ok": False,
            "status": "invalid_token",
            "error_code": "invalid_token",
            "message": _localized_error("invalid_token", lang),
        }
    if me_status == 0 or me_status >= 400:
        logger.warning(
            "Telegram getMe failed: %s",
            redact_token(me_detail or f"HTTP {me_status}", cleaned),
        )
        code = me_err_code if me_status == 0 else "api_error"
        return {
            "ok": False,
            "status": "error",
            "error_code": code,
            "message": _localized_error(code, lang),
        }
    if not isinstance(me_data, dict):
        return {
            "ok": False,
            "status": "error",
            "error_code": "api_error",
            "message": _localized_error("api_error", lang),
        }
    if me_data.get("ok") is not True or not isinstance(me_data.get("result"), dict):
        if me_data.get("error_code") in (401, 404):
            return {
                "ok": False,
                "status": "invalid_token",
                "error_code": "invalid_token",
                "message": _localized_error("invalid_token", lang),
            }
        return {
            "ok": False,
            "status": "error",
            "error_code": "api_error",
            "message": _localized_error("api_error", lang),
        }

    raw_username = me_data["result"].get("username")
    bot_username = (
        raw_username
        if isinstance(raw_username, str) and TELEGRAM_BOT_USERNAME_RE.fullmatch(raw_username)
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
    upd_status, upd_data, upd_err_code, upd_detail = _telegram_get_json_with_retry(
        updates_url,
        token=cleaned,
        timeout=timeout,
        opener=opener,
        retry_backoff=retry_backoff,
        sleep_fn=sleep_fn,
    )
    if upd_status == 409 or (isinstance(upd_data, dict) and upd_data.get("error_code") == 409):
        return {
            "ok": False,
            "status": "webhook_conflict",
            "error_code": "webhook_conflict",
            "bot_username": bot_username,
            "message": _localized_error("webhook_conflict", lang),
        }
    if upd_status in (401, 404):
        return {
            "ok": False,
            "status": "invalid_token",
            "error_code": "invalid_token",
            "message": _localized_error("invalid_token", lang),
        }
    if upd_status == 0 or upd_status >= 400:
        logger.warning(
            "Telegram getUpdates failed: %s",
            redact_token(upd_detail or f"HTTP {upd_status}", cleaned),
        )
        code = upd_err_code if upd_status == 0 else "api_error"
        return {
            "ok": False,
            "status": "error",
            "error_code": code,
            "message": _localized_error(code, lang),
        }
    if (
        not isinstance(upd_data, dict)
        or upd_data.get("ok") is not True
        or not isinstance(upd_data.get("result"), list)
    ):
        return {
            "ok": False,
            "status": "error",
            "error_code": "api_error",
            "message": _localized_error("api_error", lang),
        }

    found = _extract_chat_from_updates(upd_data["result"])
    if found is None:
        return {
            "ok": True,
            "status": "waiting_for_message",
            "bot_username": bot_username,
            "message": translate("tg.waiting_for_message", lang=lang),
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
