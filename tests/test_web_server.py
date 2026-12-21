"""Integration & security tests for the hardened 127.0.0.1 FaceLock web server."""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_lock.lockers import LockResult
from face_lock.recognizer import AnalysisResult, FaceDetection
from face_lock.storage import load_encodings
from face_lock.web.controller import FaceLockController
from face_lock.web.server import FaceLockHTTPServer, create_web_server


class _FakeCamera:
    """Thread-safe fake camera tracking concurrent open count."""

    active_opens: int = 0
    max_concurrent_opens: int = 0
    _lock = threading.Lock()

    def __init__(self, *, opened: bool = True) -> None:
        self._opened = opened
        self._released = False
        if opened:
            with _FakeCamera._lock:
                _FakeCamera.active_opens += 1
                _FakeCamera.max_concurrent_opens = max(
                    _FakeCamera.max_concurrent_opens,
                    _FakeCamera.active_opens,
                )

    def isOpened(self) -> bool:
        return self._opened and not self._released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened():
            return False, None
        return True, np.full((64, 64, 3), 120, dtype=np.uint8)

    def release(self) -> None:
        if self._opened and not self._released:
            self._released = True
            with _FakeCamera._lock:
                _FakeCamera.active_opens -= 1


class _FakeRecognizer:
    """Controllable mock recognizer for enrollment & monitoring tests."""

    def __init__(self) -> None:
        self.face_mode: str = "single"  # "single" | "none" | "multiple"
        self.owner_vec = np.linspace(0.0, 0.25, 128, dtype=np.float64)

    def ensure_ready(self) -> None:
        return None

    def detect_locations_rgb(self, rgb_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self.face_mode == "none":
            return []
        if self.face_mode == "multiple":
            return [(5, 25, 25, 5), (30, 55, 55, 30)]
        return [(10, 40, 40, 10)]

    def encode_faces_rgb(self, rgb_frame: np.ndarray, locations: Any) -> list[np.ndarray]:
        return [self.owner_vec.copy() for _ in locations]

    def analyze_frame(
        self, frame_bgr: np.ndarray, known_encodings: np.ndarray, tolerance: float
    ) -> AnalysisResult:
        return AnalysisResult(
            detections=(FaceDetection(location=(10, 40, 40, 10), is_known=True, min_distance=0.1),),
            owner_present=True,
            unknown_present=False,
            face_count=1,
        )

    def confirm_full_res(
        self,
        frame_bgr: np.ndarray,
        known_encodings: np.ndarray,
        tolerance: float,
        *,
        require_no_owner: bool = True,
    ) -> tuple[bool, bool]:
        return False, True


class _FakeLocker:
    @property
    def name(self) -> str:
        return "mock"

    def lock(self) -> LockResult:
        return LockResult(success=True, locker="mock", method="noop")

    def is_screen_locked(self) -> bool | None:
        return False


class _FakeHTTPResp:
    def __init__(self, status: int = 200, body: bytes = b'{"ok": true}') -> None:
        self.status = status
        self._body = body

    def read(self, size: int = -1) -> bytes:
        return self._body[:size] if size >= 0 else self._body

    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _raw_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.putrequest(method, path, skip_host=bool(headers and "Host" in headers))
        if headers:
            for k, v in headers.items():
                conn.putheader(k, v)
        if body is not None and (not headers or "Content-Length" not in headers):
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        resp_body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp_body
    finally:
        conn.close()


@pytest.fixture()
def web_env(tmp_path: Path):
    _FakeCamera.active_opens = 0
    _FakeCamera.max_concurrent_opens = 0
    recognizer = _FakeRecognizer()
    tg_requests: list[str] = []

    def fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeHTTPResp:
        tg_requests.append(req.full_url)
        return _FakeHTTPResp(status=200, body=b'{"ok": true}')

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=recognizer,  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=lambda _idx: _FakeCamera(opened=True),
        urlopen=fake_urlopen,
        annotate_preview=False,
    )
    server = create_web_server(controller, port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield {
            "server": server,
            "port": server.bound_port,
            "csrf": server.csrf_token,
            "session": server.session_token,
            "controller": controller,
            "recognizer": recognizer,
            "tg_requests": tg_requests,
            "tmp_path": tmp_path,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        controller.shutdown()


def _auth_headers(
    web_env: dict[str, Any],
    *,
    csrf: str | None = None,
    session: str | None = None,
    json_ct: bool = True,
) -> dict[str, str]:
    port = web_env["port"]
    headers = {
        "Host": f"127.0.0.1:{port}",
        "Origin": f"http://127.0.0.1:{port}",
        "X-FaceLock-Token": web_env["csrf"] if csrf is None else csrf,
        "Cookie": f"facelock_session={web_env['session'] if session is None else session}",
    }
    if json_ct:
        headers["Content-Type"] = "application/json"
    return headers


def test_server_refuses_non_loopback_bind(tmp_path: Path) -> None:
    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        locker=_FakeLocker(),
    )
    try:
        with pytest.raises(ValueError, match="127.0.0.1"):
            FaceLockHTTPServer(("0.0.0.0", 0), controller)
    finally:
        controller.shutdown()


def test_index_security_headers_cookie_and_csrf_meta(web_env: dict[str, Any]) -> None:
    port = web_env["port"]
    csrf = web_env["csrf"]

    status, headers, body = _raw_request(port, "GET", "/", headers={"Host": f"127.0.0.1:{port}"})
    assert status == 200
    assert headers["cache-control"] == "private, no-store"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["cross-origin-resource-policy"] == "same-origin"
    csp = headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "style-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp

    cookie = headers["set-cookie"]
    assert "HttpOnly" in cookie
    assert "SameSite=Strict" in cookie

    html = body.decode("utf-8")
    m = re.search(r'<meta name="facelock-csrf" content="([^"]+)">', html)
    assert m is not None
    assert m.group(1) == csrf

    # Static assets also served with strict security headers.
    for asset_path, expected_ct in (
        ("/static/styles.css", "text/css"),
        ("/static/app.js", "application/javascript"),
    ):
        st, hdrs, asset_body = _raw_request(
            port, "GET", asset_path, headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st == 200
        assert expected_ct in hdrs["content-type"]
        assert hdrs["x-content-type-options"] == "nosniff"
        assert len(asset_body) > 100


def test_dns_rebinding_and_csrf_origin_guards(web_env: dict[str, Any]) -> None:
    port = web_env["port"]
    csrf = web_env["csrf"]

    # DNS-rebinding Host header rejected with 403.
    st, _, _ = _raw_request(port, "GET", "/api/status", headers={"Host": f"evil.example:{port}"})
    assert st == 403

    # Missing CSRF token -> 403.
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/disarm",
        headers={"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"},
    )
    assert st == 403

    # Wrong CSRF token -> 403.
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/disarm",
        headers=_auth_headers(web_env, csrf="wrong-token"),
        body=b"{}",
    )
    assert st == 403

    # Cross-origin Origin header -> 403.
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/disarm",
        headers={
            "Host": f"127.0.0.1:{port}",
            "Origin": "http://attacker.example",
            "X-FaceLock-Token": csrf,
            "Cookie": f"facelock_session={web_env['session']}",
        },
    )
    assert st == 403

    # Missing both Origin and Referer -> 403.
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/disarm",
        headers={
            "Host": f"127.0.0.1:{port}",
            "X-FaceLock-Token": csrf,
            "Cookie": f"facelock_session={web_env['session']}",
        },
    )
    assert st == 403


def test_body_size_cap_413_and_content_type_415(web_env: dict[str, Any]) -> None:
    port = web_env["port"]

    # Non-JSON Content-Type on POST /api/config -> 415.
    headers = _auth_headers(web_env, json_ct=False)
    headers["Content-Type"] = "text/plain"
    st, _, _ = _raw_request(port, "POST", "/api/config", headers=headers, body=b'{"tolerance":0.5}')
    assert st == 415

    # >64 KiB JSON payload -> 413.
    oversized = b'{"tg_chat_id":"' + (b"a" * (65 * 1024)) + b'"}'
    st, _, _ = _raw_request(
        port, "POST", "/api/config", headers=_auth_headers(web_env), body=oversized
    )
    assert st == 413


def test_config_masks_telegram_token_preserves_on_blank_and_clears_explicitly(
    web_env: dict[str, Any],
) -> None:
    port = web_env["port"]
    secret_token = "123456789:AAH_SuperSecretToken_9999"

    # Save token + chat id.
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/config",
        headers=_auth_headers(web_env),
        body=json.dumps({"tg_token": secret_token, "tg_chat_id": "424242"}).encode(),
    )
    assert st == 200
    cfg = json.loads(body)
    assert cfg["tg_configured"] is True
    assert cfg["tg_token_masked"] == "••••9999"
    assert cfg["tg_chat_id"] == "424242"
    assert secret_token not in body.decode("utf-8")

    # GET /api/config never returns raw token.
    st, _, body = _raw_request(port, "GET", "/api/config", headers={"Host": f"127.0.0.1:{port}"})
    assert st == 200
    assert secret_token not in body.decode("utf-8")
    assert json.loads(body)["tg_token_masked"] == "••••9999"

    # Saving config with blank/omitted token preserves existing token.
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/config",
        headers=_auth_headers(web_env),
        body=json.dumps({"tolerance": 0.50, "tg_token": ""}).encode(),
    )
    assert st == 200
    cfg2 = json.loads(body)
    assert cfg2["tolerance"] == 0.50
    assert cfg2["tg_configured"] is True
    assert cfg2["tg_token_masked"] == "••••9999"

    # Telegram test endpoint works with saved token.
    st, _, body = _raw_request(
        port, "POST", "/api/telegram/test", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    assert json.loads(body)["sent"] is True
    assert len(web_env["tg_requests"]) == 1

    # Explicit clear_tg_token clears the token.
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/config",
        headers=_auth_headers(web_env),
        body=json.dumps({"clear_tg_token": True}).encode(),
    )
    assert st == 200
    cfg3 = json.loads(body)
    assert cfg3["tg_configured"] is False
    assert cfg3["tg_token_masked"] == ""

    # Invalid tolerance rejected by AppConfig.validate() with 400.
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/config",
        headers=_auth_headers(web_env),
        body=json.dumps({"tolerance": 0.0}).encode(),
    )
    assert st == 400


def test_snapshot_path_traversal_and_crud(web_env: dict[str, Any]) -> None:
    port = web_env["port"]
    snaps_dir: Path = web_env["tmp_path"] / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)

    valid_name = "intruder_20261221_101530_123456.jpg"
    (snaps_dir / valid_name).write_bytes(b"\xff\xd8VALIDJPEG\xff\xd9")

    # Create a secret file outside snapshots_dir and a symlink inside snapshots_dir.
    outside_secret = web_env["tmp_path"] / "secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")
    symlink_name = "intruder_20261221_101531_123456.jpg"
    try:
        (snaps_dir / symlink_name).symlink_to(outside_secret)
        has_symlink = True
    except OSError:
        has_symlink = False

    # Traversal attempts rejected with 400/404.
    for bad_path in (
        "/api/snapshots/..%2Fsecret.txt",
        "/api/snapshots/../../etc/passwd",
        "/api/snapshots/not_valid.jpg",
        "/api/snapshots/intruder_20261221_101530_123456.jpg%2Fextra",
    ):
        st, _, _ = _raw_request(port, "GET", bad_path, headers={"Host": f"127.0.0.1:{port}"})
        assert st in (400, 404)

    if has_symlink:
        st, _, _ = _raw_request(
            port,
            "GET",
            f"/api/snapshots/{symlink_name}",
            headers={"Host": f"127.0.0.1:{port}"},
        )
        assert st == 404

    # Listing only returns valid regular snapshot files.
    st, _, body = _raw_request(port, "GET", "/api/snapshots", headers={"Host": f"127.0.0.1:{port}"})
    assert st == 200
    snaps = json.loads(body)["snapshots"]
    assert [s["filename"] for s in snaps] == [valid_name]

    # Valid snapshot bytes returned.
    st, hdrs, body = _raw_request(
        port, "GET", f"/api/snapshots/{valid_name}", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert hdrs["content-type"] == "image/jpeg"
    assert body == b"\xff\xd8VALIDJPEG\xff\xd9"

    # DELETE /api/snapshots clears snapshots.
    st, _, body = _raw_request(
        port, "DELETE", "/api/snapshots", headers=_auth_headers(web_env, json_ct=False)
    )
    assert st == 200
    assert json.loads(body)["deleted"] == 1


def test_three_angle_enrollment_hot_reload_arm_disarm_and_single_camera_owner(
    web_env: dict[str, Any],
) -> None:
    port = web_env["port"]
    recognizer: _FakeRecognizer = web_env["recognizer"]
    enc_path: Path = web_env["tmp_path"] / "encodings.npz"

    # Idle preview returns 204.
    st, _, _ = _raw_request(port, "GET", "/api/preview.jpg", headers={"Host": f"127.0.0.1:{port}"})
    assert st == 204

    # Cannot arm before enrollment.
    st, _, _ = _raw_request(
        port, "POST", "/api/arm", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 400

    # Start guided 5-sample continuous enrollment.
    st, _, body = _raw_request(
        port, "POST", "/api/enrollment/start", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    assert json.loads(body)["active"] is True

    # Before first preview frame is analyzed, live_face_count must be None (no false warning).
    st, _, status_body = _raw_request(
        port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert json.loads(status_body)["enrollment"]["live_face_count"] is None

    # Preview returns 200 JPEG while enrolling.
    st, hdrs, jpeg_body = _raw_request(
        port, "GET", "/api/preview.jpg", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert hdrs["content-type"] == "image/jpeg"
    assert jpeg_body.startswith(b"\xff\xd8")

    # Reject no_face and multiple_faces frames.
    recognizer.face_mode = "none"
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/enrollment/capture",
        headers=_auth_headers(web_env),
        body=json.dumps({"angle": "front"}).encode(),
    )
    assert st == 200
    assert json.loads(body)["status"] == "no_face"
    assert json.loads(body)["accepted"] is False

    recognizer.face_mode = "multiple"
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/enrollment/capture",
        headers=_auth_headers(web_env),
        body=json.dumps({"angle": "front"}).encode(),
    )
    assert st == 200
    assert json.loads(body)["status"] == "multiple_faces"
    assert json.loads(body)["accepted"] is False

    # Capture 5 continuous samples (front, front, left, right, front).
    recognizer.face_mode = "single"
    last_payload: dict[str, Any] = {}
    for idx, angle in enumerate(("front", "front", "left", "right", "front"), start=1):
        st, _, body = _raw_request(
            port,
            "POST",
            "/api/enrollment/capture",
            headers=_auth_headers(web_env),
            body=json.dumps({"angle": angle}).encode(),
        )
        assert st == 200
        last_payload = json.loads(body)
        assert last_payload["status"] == "ok"
        assert last_payload["accepted"] is True
        assert last_payload["total_captured"] == idx
        assert last_payload["total_required"] == 5

    assert last_payload["all_captured"] is True
    assert last_payload["total_captured"] == 5

    # Complete enrollment -> atomic .npz save + immediate hot-reload.
    st, _, body = _raw_request(
        port, "POST", "/api/enrollment/complete", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    completed = json.loads(body)
    assert completed["saved"] is True
    assert completed["encodings_count"] == 5
    assert enc_path.is_file()
    assert load_encodings(enc_path, legacy_path=None).shape == (5, 128)

    # Arm immediately without restarting!
    st, _, body = _raw_request(
        port, "POST", "/api/arm", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    assert json.loads(body)["armed"] is True

    # Wait briefly for monitor grabber to start, then enter enrollment while armed:
    # camera must never be double-opened!
    time.sleep(0.05)
    st, _, _ = _raw_request(
        port, "POST", "/api/enrollment/start", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    assert _FakeCamera.max_concurrent_opens == 1

    # Cancel enrollment and verify DELETE /api/enrollment wipes .npz.
    st, _, _ = _raw_request(
        port, "POST", "/api/enrollment/cancel", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200

    st, _, body = _raw_request(
        port, "DELETE", "/api/enrollment", headers=_auth_headers(web_env, json_ct=False)
    )
    assert st == 200
    assert json.loads(body)["deleted"] is True
    assert not enc_path.exists()


def test_enrollment_preview_does_not_hold_op_lock_during_detection(
    web_env: dict[str, Any],
) -> None:
    """PR #4 P1: slow preview face detection must not starve /api/status or cancel."""
    port = web_env["port"]
    recognizer: _FakeRecognizer = web_env["recognizer"]

    st, _, _ = _raw_request(
        port, "POST", "/api/enrollment/start", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200

    entered_detect = threading.Event()
    release_detect = threading.Event()
    seen_shapes: list[tuple[int, ...]] = []
    orig_detect = recognizer.detect_locations_rgb

    def slow_detect(rgb_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        seen_shapes.append(rgb_frame.shape)
        entered_detect.set()
        release_detect.wait(timeout=5.0)
        return orig_detect(rgb_frame)

    recognizer.detect_locations_rgb = slow_detect  # type: ignore[method-assign]

    preview_result: list[int] = []

    def fetch_preview() -> None:
        code, _, _ = _raw_request(
            port, "GET", "/api/preview.jpg", headers={"Host": f"127.0.0.1:{port}"}
        )
        preview_result.append(code)

    t = threading.Thread(target=fetch_preview, daemon=True)
    t.start()
    try:
        assert entered_detect.wait(timeout=3.0)
        # Small frames (<= 640px wide) keep 1.0x resolution so slight side turns stay sharp.
        assert seen_shapes and seen_shapes[0][:2] == (64, 64)

        # /api/status and /api/enrollment/cancel MUST complete immediately while
        # slow_detect is blocked, proving _op_lock is NOT held during detection.
        st_status, _, _ = _raw_request(
            port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st_status == 200

        st_cancel, _, _ = _raw_request(
            port, "POST", "/api/enrollment/cancel", headers=_auth_headers(web_env), body=b"{}"
        )
        assert st_cancel == 200
    finally:
        release_detect.set()
        t.join(timeout=3.0)

    assert preview_result == [200]


def test_error_responses_close_connection_to_prevent_keepalive_desync(
    web_env: dict[str, Any],
) -> None:
    """PR #4 P2: early-rejected 403/413/415 responses must send Connection: close."""
    port = web_env["port"]

    # 403 with request body (bad CSRF token) -> Connection: close
    st, hdrs, _ = _raw_request(
        port,
        "POST",
        "/api/config",
        headers=_auth_headers(web_env, csrf="invalid"),
        body=b'{"tolerance":0.5}',
    )
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"

    # 415 with request body -> Connection: close
    bad_ct_headers = _auth_headers(web_env, json_ct=False)
    bad_ct_headers["Content-Type"] = "text/plain"
    st, hdrs, _ = _raw_request(
        port, "POST", "/api/config", headers=bad_ct_headers, body=b'{"tolerance":0.5}'
    )
    assert st == 415
    assert hdrs.get("connection", "").lower() == "close"

    # 413 with oversized request body -> Connection: close
    oversized = b'{"tg_chat_id":"' + (b"x" * (65 * 1024)) + b'"}'
    st, hdrs, _ = _raw_request(
        port, "POST", "/api/config", headers=_auth_headers(web_env), body=oversized
    )
    assert st == 413
    assert hdrs.get("connection", "").lower() == "close"


def test_mutating_routes_enforce_session_cookie_alongside_csrf(
    web_env: dict[str, Any],
) -> None:
    """PR #4 P3: mutating routes require both valid facelock_session cookie and CSRF token."""
    port = web_env["port"]

    # Valid CSRF + Origin, missing Cookie -> 403.
    no_cookie_headers = _auth_headers(web_env)
    del no_cookie_headers["Cookie"]
    st, _, _ = _raw_request(port, "POST", "/api/disarm", headers=no_cookie_headers, body=b"{}")
    assert st == 403

    # Valid CSRF + Origin, wrong session cookie -> 403.
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/disarm",
        headers=_auth_headers(web_env, session="wrong-session-token"),
        body=b"{}",
    )
    assert st == 403

    # Both valid session cookie and valid CSRF token -> 200.
    st, _, _ = _raw_request(
        port, "POST", "/api/disarm", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
