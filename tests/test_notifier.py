"""Unit tests for stdlib Telegram notifier and bot-token redaction."""

from __future__ import annotations

import io
import logging
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from face_lock.notifier import TelegramNotifier, redact_token

SECRET_TOKEN = "987654321:AAH_SuperSecretBotToken_XYZ123"


class _FakeResponse:
    def __init__(self, status: int = 200, body: bytes = b'{"ok": true}') -> None:
        self.status = status
        self._body = body
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return self._body[:size] if size >= 0 else self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


def test_send_intruder_alert_posts_multipart_photo(tmp_path: Path) -> None:
    snap = tmp_path / "intruder.jpg"
    snap.write_bytes(b"\xff\xd8FAKEJPEG\xff\xd9")

    captured: list[tuple[urllib.request.Request, float]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0):
        captured.append((req, timeout))
        return _FakeResponse()

    notifier = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=fake_urlopen)
    result = notifier.send_intruder_alert(snap, reason="shoulder_surf")

    assert result.sent is True
    assert result.error == ""
    assert len(captured) == 1

    req, timeout = captured[0]
    assert timeout == 15.0
    assert req.full_url == f"https://api.telegram.org/bot{SECRET_TOKEN}/sendPhoto"
    assert req.data is not None
    assert b"424242" in req.data
    assert b"shoulder-surfing" in req.data
    assert b"\xff\xd8FAKEJPEG\xff\xd9" in req.data


def test_send_test_alert_posts_send_message() -> None:
    captured: list[urllib.request.Request] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0):
        captured.append(req)
        return _FakeResponse()

    notifier = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=fake_urlopen)
    result = notifier.send_test_alert()

    assert result.sent is True
    assert len(captured) == 1
    assert captured[0].full_url == f"https://api.telegram.org/bot{SECRET_TOKEN}/sendMessage"
    assert captured[0].data is not None
    assert b"chat_id=424242" in captured[0].data


def test_unconfigured_notifier_makes_no_requests(tmp_path: Path) -> None:
    called = False

    def fail_urlopen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Should not perform HTTP calls when unconfigured")

    snap = tmp_path / "intruder.jpg"
    snap.write_bytes(b"\xff\xd8\xff\xd9")

    notifier = TelegramNotifier("", "", urlopen=fail_urlopen)
    assert notifier.is_configured is False
    assert notifier.send_test_alert().sent is False
    assert notifier.send_intruder_alert(snap).sent is False
    assert called is False


def test_http_error_redacts_bot_token_from_result_and_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    snap = tmp_path / "intruder.jpg"
    snap.write_bytes(b"\xff\xd8\xff\xd9")

    leaked_url = f"https://api.telegram.org/bot{SECRET_TOKEN}/sendPhoto"

    def raise_http_error(req, timeout=15.0):
        raise urllib.error.HTTPError(
            url=leaked_url,
            code=401,
            msg=f"Unauthorized for {leaked_url}",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b""),
        )

    notifier = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=raise_http_error)

    with caplog.at_level(logging.WARNING):
        result = notifier.send_intruder_alert(snap)

    assert result.sent is False
    assert SECRET_TOKEN not in result.error
    assert "987654321" not in result.error
    assert "bot[REDACTED]" in result.error

    for record in caplog.records:
        assert SECRET_TOKEN not in record.getMessage()
        assert "987654321" not in record.getMessage()


def test_url_error_and_repr_never_leak_token(caplog: pytest.LogCaptureFixture) -> None:
    def raise_url_error(req, timeout=15.0):
        raise urllib.error.URLError(
            f"Connection refused to https://api.telegram.org/bot{SECRET_TOKEN}/sendMessage"
        )

    notifier = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=raise_url_error)
    assert SECRET_TOKEN not in repr(notifier)

    with caplog.at_level(logging.WARNING):
        result = notifier.send_test_alert()

    assert result.sent is False
    assert SECRET_TOKEN not in result.error
    assert "bot[REDACTED]" in result.error
    assert all(SECRET_TOKEN not in rec.getMessage() for rec in caplog.records)


def test_telegram_ok_false_body_returns_failure() -> None:
    def ok_false_urlopen(req, timeout=15.0):
        return _FakeResponse(
            status=200,
            body=f'{{"ok": false, "description": "bad token {SECRET_TOKEN}"}}'.encode(),
        )

    notifier = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=ok_false_urlopen)
    result = notifier.send_test_alert()
    assert result.sent is False
    assert SECRET_TOKEN not in result.error
    assert "[REDACTED]" in result.error


def test_redact_token_strips_generic_bot_urls_without_explicit_token() -> None:
    raw = "Failed POST https://api.telegram.org/bot112233445:AABBccDD_eeFF/sendPhoto"
    cleaned = redact_token(raw)
    assert "112233445" not in cleaned
    assert "AABBccDD_eeFF" not in cleaned
    assert "api.telegram.org/bot[REDACTED]/sendPhoto" in cleaned


def test_response_read_capped_at_64kib_and_http_error_closed() -> None:
    """QA-004 + carryover #3: cap response.read(65_536) and close HTTPError in finally."""
    resp = _FakeResponse(status=200, body=b'{"ok": true}')
    notifier = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=lambda req, timeout=15.0: resp)
    assert notifier.send_test_alert().sent is True
    assert resp.read_sizes == [65_536]

    closed_flag = False

    class _TrackedHTTPError(urllib.error.HTTPError):
        def close(self) -> None:
            nonlocal closed_flag
            closed_flag = True
            super().close()

    def raise_tracked(req, timeout=15.0):
        raise _TrackedHTTPError(
            url=f"https://api.telegram.org/bot{SECRET_TOKEN}/sendMessage",
            code=500,
            msg="Server Error",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b""),
        )

    notifier_err = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=raise_tracked)
    res = notifier_err.send_test_alert()
    assert res.sent is False
    assert closed_flag is True
