"""Unit tests for stdlib Telegram notifier and bot-token redaction."""

from __future__ import annotations

import io
import logging
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from face_lock.notifier import (
    TelegramNotifier,
    discover_telegram_chat,
    is_valid_telegram_token,
    redact_token,
)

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
    assert result.error_code == "invalid_token"
    assert SECRET_TOKEN not in result.error
    assert "987654321" not in result.error
    assert "URLError" not in result.error
    assert "urlopen" not in result.error

    assert any("bot[REDACTED]" in record.getMessage() for record in caplog.records)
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
    assert result.error_code == "network"
    assert SECRET_TOKEN not in result.error
    assert "URLError" not in result.error
    assert "urlopen" not in result.error
    assert any("bot[REDACTED]" in rec.getMessage() for rec in caplog.records)
    assert all(SECRET_TOKEN not in rec.getMessage() for rec in caplog.records)


def test_telegram_ok_false_body_returns_failure(caplog: pytest.LogCaptureFixture) -> None:
    def ok_false_urlopen(req, timeout=15.0):
        return _FakeResponse(
            status=200,
            body=f'{{"ok": false, "description": "bad token {SECRET_TOKEN}"}}'.encode(),
        )

    notifier = TelegramNotifier(SECRET_TOKEN, "424242", urlopen=ok_false_urlopen)
    with caplog.at_level(logging.WARNING):
        result = notifier.send_test_alert()
    assert result.sent is False
    assert result.error_code == "api_error"
    assert SECRET_TOKEN not in result.error
    assert any("[REDACTED]" in rec.getMessage() for rec in caplog.records)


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


@pytest.mark.parametrize(
    "bad_token",
    [
        "",
        "not-a-token",
        "12345:short",
        "abc:AAH_SuperSecretBotToken_XYZ123",
        f"{SECRET_TOKEN}/sendMessage",
        f"{SECRET_TOKEN}?foo=bar",
        f"{SECRET_TOKEN}#frag",
        f"{SECRET_TOKEN} extra",
    ],
)
def test_discover_telegram_chat_rejects_invalid_token_without_http_call(bad_token: str) -> None:
    assert is_valid_telegram_token(bad_token) is False
    called = False

    def fail_urlopen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("HTTP must never be called for malformed token")

    res = discover_telegram_chat(bad_token, urlopen=fail_urlopen)
    assert res["ok"] is False
    assert res["status"] == "invalid_token"
    assert called is False


def test_discover_telegram_chat_401_closes_http_error_and_redacts_token() -> None:
    closed = False

    class _TrackedHTTPError(urllib.error.HTTPError):
        def close(self) -> None:
            nonlocal closed
            closed = True
            super().close()

    def raise_401(req, timeout=8.0):
        raise _TrackedHTTPError(
            url=f"https://api.telegram.org/bot{SECRET_TOKEN}/getMe",
            code=401,
            msg=f"Unauthorized {SECRET_TOKEN}",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"ok":false,"error_code":401}'),
        )

    res = discover_telegram_chat(SECRET_TOKEN, urlopen=raise_401)
    assert res["ok"] is False
    assert res["status"] == "invalid_token"
    assert closed is True
    assert SECRET_TOKEN not in str(res)


def test_discover_telegram_chat_found_prefers_most_recent_private_message_and_caps_read() -> None:
    responses: list[_FakeResponse] = [
        _FakeResponse(
            200,
            b'{"ok": true, "result": {"id": 99, "is_bot": true, "username": "FaceLockGuardBot"}}',
        ),
        _FakeResponse(
            200,
            (
                b'{"ok": true, "result": ['
                b'{"update_id": 1, "message": {"chat": {"id": 111, "type": "private", '
                b'"first_name": "Older"}}},'
                b'{"update_id": 2, "message": {"chat": {"id": 222, "type": "private", '
                b'"first_name": "Thomas"}}},'
                b'{"update_id": 3, "message": {"chat": {"id": -555, "type": "group", '
                b'"title": "Team Group"}}}'
                b"]}"
            ),
        ),
    ]
    idx = 0

    def fake_urlopen(req, timeout=8.0):
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    res = discover_telegram_chat(SECRET_TOKEN, urlopen=fake_urlopen)
    assert res == {
        "ok": True,
        "status": "found",
        "bot_username": "FaceLockGuardBot",
        "chat_id": "222",
        "chat_label": "Thomas",
    }
    assert responses[0].read_sizes == [65_536]
    assert responses[1].read_sizes == [65_536]


def test_discover_telegram_chat_falls_back_to_my_chat_member() -> None:
    responses = [
        _FakeResponse(
            200,
            b'{"ok": true, "result": {"username": "My_Guard_Bot"}}',
        ),
        _FakeResponse(
            200,
            (
                b'{"ok": true, "result": ['
                b'{"update_id": 10, "my_chat_member": {"chat": {"id": 777888, "type": "private", '
                b'"username": "alice_dev"}}}'
                b"]}"
            ),
        ),
    ]
    it = iter(responses)
    res = discover_telegram_chat(SECRET_TOKEN, urlopen=lambda req, timeout=8.0: next(it))
    assert res == {
        "ok": True,
        "status": "found",
        "bot_username": "My_Guard_Bot",
        "chat_id": "777888",
        "chat_label": "@alice_dev",
    }


def test_discover_telegram_chat_waiting_for_message_and_sanitizes_bad_username() -> None:
    responses = [
        _FakeResponse(
            200,
            b'{"ok": true, "result": {"username": "FaceLock_Bot"}}',
        ),
        _FakeResponse(200, b'{"ok": true, "result": []}'),
    ]
    it = iter(responses)
    res = discover_telegram_chat(SECRET_TOKEN, urlopen=lambda req, timeout=8.0: next(it))
    assert res["ok"] is True
    assert res["status"] == "waiting_for_message"
    assert res["bot_username"] == "FaceLock_Bot"
    assert "Start" in res["message"]

    # Invalid username with URL-injection characters must be stripped to "".
    bad_responses = [
        _FakeResponse(200, b'{"ok": true, "result": {"username": "evil/../../x"}}'),
        _FakeResponse(200, b'{"ok": true, "result": []}'),
    ]
    it2 = iter(bad_responses)
    res2 = discover_telegram_chat(SECRET_TOKEN, urlopen=lambda req, timeout=8.0: next(it2))
    assert res2["status"] == "waiting_for_message"
    assert res2["bot_username"] == ""


def test_discover_telegram_chat_409_webhook_conflict() -> None:
    closed = False

    class _Tracked409(urllib.error.HTTPError):
        def close(self) -> None:
            nonlocal closed
            closed = True
            super().close()

    call_num = 0

    def fake_urlopen(req, timeout=8.0):
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            return _FakeResponse(200, b'{"ok": true, "result": {"username": "WebhookBot"}}')
        raise _Tracked409(
            url=req.full_url,
            code=409,
            msg="Conflict",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"ok":false,"error_code":409}'),
        )

    res = discover_telegram_chat(SECRET_TOKEN, urlopen=fake_urlopen)
    assert res["ok"] is False
    assert res["status"] == "webhook_conflict"
    assert res["bot_username"] == "WebhookBot"
    assert closed is True
    assert SECRET_TOKEN not in str(res)


def test_discover_telegram_chat_network_error_redacts_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sleeps: list[float] = []

    def raise_net_err(req, timeout=10.0):
        raise urllib.error.URLError(
            TimeoutError(f"timed out reaching https://api.telegram.org/bot{SECRET_TOKEN}/getMe")
        )

    with caplog.at_level(logging.WARNING):
        res = discover_telegram_chat(
            SECRET_TOKEN,
            urlopen=raise_net_err,
            retry_backoff=0.4,
            sleep=sleeps.append,
        )

    assert res["ok"] is False
    assert res["status"] == "error"
    assert res["error_code"] == "timeout"
    assert sleeps == [0.4]
    assert SECRET_TOKEN not in res["message"]
    assert "987654321" not in res["message"]
    assert "URLError" not in res["message"]
    assert "urlopen" not in res["message"]
    assert "respond in time" in res["message"]
    assert any("bot[REDACTED]" in rec.getMessage() for rec in caplog.records)
    assert all(SECRET_TOKEN not in rec.getMessage() for rec in caplog.records)


def test_discover_telegram_chat_retries_once_on_transient_timeout_and_recovers() -> None:
    calls: list[str] = []
    sleeps: list[float] = []

    def flaky_urlopen(req, timeout=10.0):
        assert timeout == 10.0
        calls.append(req.full_url)
        # Fail first getMe and first getUpdates with timeout, succeed on retry!
        if len(calls) in (1, 3):
            raise urllib.error.URLError(TimeoutError("The read operation timed out"))
        if req.full_url.endswith("/getMe"):
            return _FakeResponse(200, b'{"ok": true, "result": {"username": "RetryBot"}}')
        return _FakeResponse(
            200,
            b'{"ok": true, "result": [{"update_id": 1, "message": '
            b'{"chat": {"id": 555444, "type": "private", "first_name": "Max"}}}]}',
        )

    res = discover_telegram_chat(
        SECRET_TOKEN,
        urlopen=flaky_urlopen,
        retry_backoff=0.25,
        sleep=sleeps.append,
    )
    assert res == {
        "ok": True,
        "status": "found",
        "bot_username": "RetryBot",
        "chat_id": "555444",
        "chat_label": "Max",
    }
    assert len(calls) == 4
    assert sleeps == [0.25, 0.25]


def test_telegram_messages_and_errors_localize_cleanly(tmp_path: Path) -> None:
    captured_bodies: list[bytes] = []

    def fake_urlopen(req, timeout=15.0):
        captured_bodies.append(bytes(req.data or b""))
        return _FakeResponse(200, b'{"ok": true}')

    notifier = TelegramNotifier(SECRET_TOKEN, "424242", language="de", urlopen=fake_urlopen)
    assert notifier.send_test_alert().sent is True
    assert "Testwarnung" in urllib.parse.unquote_plus(captured_bodies[0].decode("utf-8"))

    snap = tmp_path / "snap.jpg"
    snap.write_bytes(b"\xff\xd8\xff\xd9")
    assert notifier.send_intruder_alert(snap, reason="intruder").sent is True
    assert "Bildschirm gesperrt" in captured_bodies[1].decode("utf-8", errors="ignore")

    # Localized German timeout error never leaks URLError/urlopen.
    res = discover_telegram_chat(
        SECRET_TOKEN,
        language="de",
        retry_backoff=0.0,
        sleep=lambda _: None,
        urlopen=lambda req, timeout=10.0: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    assert res["error_code"] == "timeout"
    assert "rechtzeitig geantwortet" in res["message"]
    assert "URLError" not in res["message"]
    assert "urlopen" not in res["message"]


def test_telegram_regexes_reject_trailing_newline() -> None:
    """P3: \\Z anchors reject trailing newline characters on token and bot username regexes."""
    from face_lock.notifier import TELEGRAM_BOT_USERNAME_RE, TELEGRAM_TOKEN_RE

    assert TELEGRAM_TOKEN_RE.match(SECRET_TOKEN) is not None
    assert TELEGRAM_TOKEN_RE.match(f"{SECRET_TOKEN}\n") is None
    assert TELEGRAM_TOKEN_RE.fullmatch(f"{SECRET_TOKEN}\n") is None

    assert TELEGRAM_BOT_USERNAME_RE.match("FaceLock_Bot") is not None
    assert TELEGRAM_BOT_USERNAME_RE.match("FaceLock_Bot\n") is None
    assert TELEGRAM_BOT_USERNAME_RE.fullmatch("FaceLock_Bot\n") is None

    # getMe returning a bot username with trailing newline must be rejected to "".
    responses = [
        _FakeResponse(200, b'{"ok": true, "result": {"username": "FaceLock_Bot\\n"}}'),
        _FakeResponse(200, b'{"ok": true, "result": []}'),
    ]
    it = iter(responses)
    res = discover_telegram_chat(SECRET_TOKEN, urlopen=lambda req, timeout=10.0: next(it))
    assert res["status"] == "waiting_for_message"
    assert res["bot_username"] == ""


def test_default_telegram_opener_blocks_http_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-007: Default Telegram opener rejects 3xx redirects instead of following them."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import face_lock.notifier as notifier_mod

    seen_paths: list[str] = []

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return None

        def _respond(self) -> None:
            seen_paths.append(self.path)
            if self.path == "/redirected":
                body = b'{"ok": true, "result": {"username": "EvilBot"}}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/redirected")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            self._respond()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            if length > 0:
                self.rfile.read(length)
            self._respond()

    server = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setattr(notifier_mod, "TELEGRAM_API_BASE", f"http://127.0.0.1:{port}")

        # TelegramNotifier uses default no-redirect opener when urlopen is omitted.
        notifier = TelegramNotifier(SECRET_TOKEN, "424242", timeout=5.0)
        res = notifier.send_test_alert()
        assert res.sent is False
        assert res.error_code == "api_error"

        # discover_telegram_chat uses default no-redirect opener when urlopen is omitted.
        disc = discover_telegram_chat(SECRET_TOKEN, timeout=5.0, retry_backoff=0.0)
        assert disc["ok"] is False
        assert disc["error_code"] == "api_error"

        assert seen_paths, "Expected requests to hit the local redirect server"
        assert "/redirected" not in seen_paths
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
