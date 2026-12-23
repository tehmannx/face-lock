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

from face_lock.config import ENV_TG_CHAT_ID, ENV_TG_TOKEN
from face_lock.lockers import LockResult
from face_lock.recognizer import AnalysisResult, FaceDetection
from face_lock.storage import load_encodings
from face_lock.web.controller import FaceLockController
from face_lock.web.server import MAX_JSON_BODY_BYTES, FaceLockHTTPServer, create_web_server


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
        frame = np.full((64, 64, 3), 120, dtype=np.uint8)
        # Asymmetric left/right column marker so mock landmarks can distinguish raw
        # vs horizontally flipped (mirrored) frames just like a real camera image.
        frame[:, 0, 0] = 200
        frame[:, -1, 0] = 50
        return True, frame

    def release(self) -> None:
        if self._opened and not self._released:
            self._released = True
            with _FakeCamera._lock:
                _FakeCamera.active_opens -= 1


class _FakeRecognizer:
    """Controllable mock recognizer for enrollment & monitoring tests."""

    def __init__(self) -> None:
        self.face_mode: str = "single"  # "single" | "none" | "multiple"
        # Desired mirror-space head yaw (-1..+1): <0 = left, 0 = center, >0 = right.
        self.pose_yaw: float = 0.0
        self.owner_vec = np.linspace(0.0, 0.25, 128, dtype=np.float64)

    def ensure_ready(self) -> None:
        return None

    def detect_locations_rgb(self, rgb_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self.face_mode == "none":
            return []
        if self.face_mode == "multiple":
            return [(5, 25, 25, 5), (30, 55, 55, 30)]
        return [(10, 40, 40, 10)]

    def detect_landmarks_rgb(
        self,
        rgb_frame: np.ndarray,
        face_locations: Any = None,
        model: str = "large",
    ) -> list[dict[str, list[tuple[int, int]]]]:
        locs = (
            face_locations
            if face_locations is not None
            else self.detect_locations_rgb(rgb_frame)
        )
        if not locs:
            return []
        # In raw BGR->RGB frames, column 0 has B(ch 2)==200; in mirrored frames, column -1 has 200.
        is_mirrored = bool(rgb_frame.shape[1] >= 2 and int(rgb_frame[0, -1, 2]) == 200)
        mid_x = 200
        half_w = 100
        nose_x = int(round(mid_x + self.pose_yaw * half_w)) if is_mirrored else int(
            round(mid_x - self.pose_yaw * half_w)
        )
        return [
            {
                "chin": [(mid_x - half_w, 180), (mid_x, 260), (mid_x + half_w, 180)],
                "nose_tip": [(nose_x, 175)],
            }
            for _ in locs
        ]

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
def web_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for var in (ENV_TG_TOKEN, ENV_TG_CHAT_ID):
        monkeypatch.delenv(var, raising=False)
    _FakeCamera.active_opens = 0
    _FakeCamera.max_concurrent_opens = 0
    recognizer = _FakeRecognizer()
    tg_requests: list[tuple[str, bytes]] = []

    def fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeHTTPResp:
        body_bytes = req.data if isinstance(req.data, (bytes, bytearray)) else b""
        tg_requests.append((req.full_url, bytes(body_bytes)))
        if req.full_url.endswith("/getMe"):
            return _FakeHTTPResp(
                status=200,
                body=b'{"ok": true, "result": {"username": "FaceLockTestBot"}}',
            )
        if "/getUpdates?" in req.full_url:
            return _FakeHTTPResp(
                status=200,
                body=(
                    b'{"ok": true, "result": [{"update_id": 1, "message": '
                    b'{"chat": {"id": 777123, "type": "private", "first_name": "Tom"}}}]}'
                ),
            )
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

    # >64 KiB Content-Length -> immediate 413 + Connection: close without reading body.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.putrequest("POST", "/api/config", skip_host=True)
        for k, v in _auth_headers(web_env).items():
            conn.putheader(k, v)
        conn.putheader("Content-Length", str(MAX_JSON_BODY_BYTES + 1024))
        conn.endheaders()
        resp = conn.getresponse()
        resp_body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    finally:
        conn.close()

    assert resp.status == 413
    assert resp_headers.get("connection", "").lower() == "close"
    assert str(MAX_JSON_BODY_BYTES) in json.loads(resp_body)["error"]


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

    # Start guided 3-pose (Center -> Slight Left -> Slight Right) enrollment.
    st, _, body = _raw_request(
        port, "POST", "/api/enrollment/start", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    started = json.loads(body)
    assert started["active"] is True
    assert started["target_pose"] == "center"
    assert started["required_count"] == 6

    # Before first preview frame is analyzed, live_face_count must be None (no false warning).
    st, _, status_body = _raw_request(
        port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    enr_before = json.loads(status_body)["enrollment"]
    assert enr_before["live_face_count"] is None
    assert enr_before["target_pose"] == "center"

    # Preview returns 200 JPEG while enrolling and populates live landmark yaw telemetry.
    recognizer.face_mode = "single"
    recognizer.pose_yaw = 0.02
    st, hdrs, jpeg_body = _raw_request(
        port, "GET", "/api/preview.jpg", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert hdrs["content-type"] == "image/jpeg"
    assert jpeg_body.startswith(b"\xff\xd8")

    st, _, status_body = _raw_request(
        port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    enr_live = json.loads(status_body)["enrollment"]
    assert enr_live["live_face_count"] == 1
    assert enr_live["live_yaw"] == pytest.approx(0.02, abs=0.015)
    assert enr_live["live_relative_yaw"] == pytest.approx(0.02, abs=0.015)
    assert enr_live["live_pose"] == "center"
    assert enr_live["target_pose"] == "center"
    assert enr_live["poses"] == {
        "center": {"captured": 0, "required": 2},
        "left": {"captured": 0, "required": 2},
        "right": {"captured": 0, "required": 2},
    }

    # Reject no_face and multiple_faces frames.
    recognizer.face_mode = "none"
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/enrollment/capture",
        headers=_auth_headers(web_env),
        body=json.dumps({"angle": "center"}).encode(),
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
        body=json.dumps({"angle": "center"}).encode(),
    )
    assert st == 200
    assert json.loads(body)["status"] == "multiple_faces"
    assert json.loads(body)["accepted"] is False

    # Attempting to capture "left" while looking straight MUST return wrong_pose
    # and MUST NOT advance captured_count.
    recognizer.face_mode = "single"
    recognizer.pose_yaw = 0.02
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/enrollment/capture",
        headers=_auth_headers(web_env),
        body=json.dumps({"angle": "left"}).encode(),
    )
    assert st == 200
    wrong = json.loads(body)
    assert wrong["status"] == "wrong_pose"
    assert wrong["accepted"] is False
    assert wrong["target_pose"] == "left"
    assert wrong["live_pose"] == "center"
    assert wrong["captured_count"] == 0

    # Pose 1: Center (2x at yaw=+0.04 -> calibrates baseline_yaw=+0.04).
    recognizer.pose_yaw = 0.04
    for expected_count in (1, 2):
        st, _, body = _raw_request(
            port,
            "POST",
            "/api/enrollment/capture",
            headers=_auth_headers(web_env),
            body=json.dumps({"angle": "center"}).encode(),
        )
        assert st == 200
        payload = json.loads(body)
        assert payload["status"] == "ok"
        assert payload["accepted"] is True
        assert payload["captured_count"] == expected_count
        assert payload["required_count"] == 6

    assert payload["baseline_yaw"] == pytest.approx(0.04, abs=0.015)
    assert payload["target_pose"] == "left"

    # Cannot complete before all 3 poses are satisfied.
    st, _, _ = _raw_request(
        port, "POST", "/api/enrollment/complete", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 400

    # Still looking straight (yaw=+0.04, delta=0.0) while target is "left" -> wrong_pose!
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/enrollment/capture",
        headers=_auth_headers(web_env),
        body=b"{}",  # omitted angle defaults to current target_pose ("left")
    )
    assert st == 200
    wrong_after_center = json.loads(body)
    assert wrong_after_center["status"] == "wrong_pose"
    assert wrong_after_center["target_pose"] == "left"
    assert wrong_after_center["captured_count"] == 2

    # Pose 2: Slight Left (yaw=-0.08 -> delta = -0.12 <= -0.10 relative to baseline +0.04).
    recognizer.pose_yaw = -0.08
    for expected_count, req_body in ((3, b"{}"), (4, json.dumps({"angle": "left"}).encode())):
        st, _, body = _raw_request(
            port,
            "POST",
            "/api/enrollment/capture",
            headers=_auth_headers(web_env),
            body=req_body,
        )
        assert st == 200
        payload = json.loads(body)
        assert payload["status"] == "ok"
        assert payload["accepted"] is True
        assert payload["captured_count"] == expected_count

    assert payload["target_pose"] == "right"

    # Pose 3: Slight Right (yaw=+0.16 -> delta = +0.12 >= +0.10 relative to baseline +0.04).
    recognizer.pose_yaw = 0.16
    for expected_count in (5, 6):
        st, _, body = _raw_request(
            port,
            "POST",
            "/api/enrollment/capture",
            headers=_auth_headers(web_env),
            body=json.dumps({"angle": "right"}).encode(),
        )
        assert st == 200
        payload = json.loads(body)
        assert payload["status"] == "ok"
        assert payload["accepted"] is True
        assert payload["captured_count"] == expected_count

    assert payload["all_captured"] is True
    assert payload["target_pose"] is None
    assert payload["poses"] == {
        "center": {"captured": 2, "required": 2},
        "left": {"captured": 2, "required": 2},
        "right": {"captured": 2, "required": 2},
    }

    # Complete enrollment -> atomic .npz save (6, 128) + immediate hot-reload.
    st, _, body = _raw_request(
        port, "POST", "/api/enrollment/complete", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    completed = json.loads(body)
    assert completed["saved"] is True
    assert completed["encodings_count"] == 6
    assert enc_path.is_file()
    assert load_encodings(enc_path, legacy_path=None).shape == (6, 128)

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
    entered_landmarks = threading.Event()
    release_landmarks = threading.Event()
    seen_shapes: list[tuple[int, ...]] = []
    orig_detect = recognizer.detect_locations_rgb
    orig_landmarks = recognizer.detect_landmarks_rgb

    def slow_detect(rgb_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        seen_shapes.append(rgb_frame.shape)
        entered_detect.set()
        release_detect.wait(timeout=5.0)
        return orig_detect(rgb_frame)

    def slow_landmarks(
        rgb_frame: np.ndarray, face_locations: Any = None, model: str = "large"
    ) -> list[dict[str, list[tuple[int, int]]]]:
        entered_landmarks.set()
        release_landmarks.wait(timeout=5.0)
        return orig_landmarks(rgb_frame, face_locations=face_locations, model=model)

    recognizer.detect_locations_rgb = slow_detect  # type: ignore[method-assign]
    recognizer.detect_landmarks_rgb = slow_landmarks  # type: ignore[method-assign]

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

        # /api/status MUST complete immediately while slow_detect is blocked.
        st_status, _, _ = _raw_request(
            port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st_status == 200

        # Release face detection and verify _op_lock is STILL released during landmark detection.
        release_detect.set()
        assert entered_landmarks.wait(timeout=3.0)

        st_status2, _, _ = _raw_request(
            port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st_status2 == 200

        st_cancel, _, _ = _raw_request(
            port, "POST", "/api/enrollment/cancel", headers=_auth_headers(web_env), body=b"{}"
        )
        assert st_cancel == 200
    finally:
        release_detect.set()
        release_landmarks.set()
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

    # 413 with oversized Content-Length -> immediate Connection: close without reading body
    oversized_headers = _auth_headers(web_env)
    oversized_headers["Content-Length"] = str(MAX_JSON_BODY_BYTES + 1024)
    st, hdrs, _ = _raw_request(port, "POST", "/api/config", headers=oversized_headers)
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


def test_telegram_detect_and_live_test_overrides(web_env: dict[str, Any]) -> None:
    """POST /api/telegram/detect and /api/telegram/test overrides & saved fallbacks."""
    port = web_env["port"]
    explicit_token = "111222333:AAH_ExplicitTestToken_ABC123"
    saved_token = "999888777:AAH_SavedConfigToken_XYZ789"
    tg_requests: list[tuple[str, bytes]] = web_env["tg_requests"]

    # 1. Detect enforces CSRF + session cookie (missing cookie -> 403 + Connection: close).
    no_cookie = _auth_headers(web_env)
    del no_cookie["Cookie"]
    st, hdrs, _ = _raw_request(
        port, "POST", "/api/telegram/detect", headers=no_cookie, body=b"{}"
    )
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"

    # 2. Detect with neither typed nor saved token -> missing_token.
    st, _, body = _raw_request(
        port, "POST", "/api/telegram/detect", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    assert json.loads(body)["status"] == "missing_token"
    assert tg_requests == []

    # 3. Detect with explicit token -> finds chat_id without saving token or leaking it.
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/telegram/detect",
        headers=_auth_headers(web_env),
        body=json.dumps({"tg_token": explicit_token}).encode(),
    )
    assert st == 200
    detected = json.loads(body)
    assert detected == {
        "ok": True,
        "status": "found",
        "bot_username": "FaceLockTestBot",
        "chat_id": "777123",
        "chat_label": "Tom",
    }
    assert explicit_token not in body.decode("utf-8")

    # 4. POST /api/telegram/test with unsaved overrides works immediately WITHOUT mutating config.
    tg_requests.clear()
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/telegram/test",
        headers=_auth_headers(web_env),
        body=json.dumps({"tg_token": explicit_token, "tg_chat_id": "777123"}).encode(),
    )
    assert st == 200
    assert json.loads(body)["sent"] is True
    assert len(tg_requests) == 1
    assert f"/bot{explicit_token}/sendMessage" in tg_requests[0][0]
    assert b"chat_id=777123" in tg_requests[0][1]

    # Confirm config.json was NOT mutated by live test override.
    st, _, cfg_body = _raw_request(
        port, "GET", "/api/config", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert json.loads(cfg_body)["tg_token_set"] is False
    assert json.loads(cfg_body)["tg_chat_id"] == ""

    # 5. Save ONLY the bot token (no chat_id yet), then detect using saved-token fallback!
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/config",
        headers=_auth_headers(web_env),
        body=json.dumps({"tg_token": saved_token}).encode(),
    )
    assert st == 200

    tg_requests.clear()
    st, _, body = _raw_request(
        port, "POST", "/api/telegram/detect", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    assert json.loads(body)["status"] == "found"
    assert any(f"/bot{saved_token}/getMe" in url for url, _ in tg_requests)
    assert saved_token not in body.decode("utf-8")

    # 6. POST /api/telegram/test with saved token + freshly typed chat_id (before Save!).
    tg_requests.clear()
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/telegram/test",
        headers=_auth_headers(web_env),
        body=json.dumps({"tg_chat_id": "777123"}).encode(),
    )
    assert st == 200
    assert json.loads(body)["sent"] is True
    assert len(tg_requests) == 1
    assert f"/bot{saved_token}/sendMessage" in tg_requests[0][0]
    assert b"chat_id=777123" in tg_requests[0][1]

    # 7. Save chat_id too, then verify empty-body / {} compatibility on POST /api/telegram/test.
    st, _, _ = _raw_request(
        port,
        "POST",
        "/api/config",
        headers=_auth_headers(web_env),
        body=json.dumps({"tg_chat_id": "777123"}).encode(),
    )
    assert st == 200

    tg_requests.clear()
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/telegram/test",
        headers=_auth_headers(web_env, json_ct=False),
        body=b"",
    )
    assert st == 200
    assert json.loads(body)["sent"] is True
    assert len(tg_requests) == 1
    assert f"/bot{saved_token}/sendMessage" in tg_requests[0][0]
    assert b"chat_id=777123" in tg_requests[0][1]


def test_i18n_endpoint_and_language_settings_persistence(web_env: dict[str, Any]) -> None:
    """GET /api/i18n, POST /api/settings language persistence, and default owner_grace=5.0."""
    port = web_env["port"]

    # Default config exposes owner_grace == 5.0 and language == "auto".
    st, _, body = _raw_request(
        port, "GET", "/api/settings", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    cfg = json.loads(body)
    assert cfg["owner_grace"] == 5.0
    assert cfg["language"] == "auto"

    # GET /api/i18n enforces Host guard and returns strict security headers + translations.
    st, _, _ = _raw_request(port, "GET", "/api/i18n", headers={"Host": f"evil.example:{port}"})
    assert st == 403

    st, hdrs, body = _raw_request(
        port, "GET", "/api/i18n?lang=de-AT", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert hdrs["cache-control"] == "private, no-store"
    assert hdrs["cross-origin-resource-policy"] == "same-origin"
    payload = json.loads(body)
    assert payload["language"] == "de"
    assert set(payload["supported"].keys()) == {"en", "es", "de", "fr", "pt", "it"}
    assert payload["translations"]["action.start_protection"] == "Schutz starten"
    assert payload["translations"]["status.armed"] == "AKTIV"

    # Persist language via POST /api/settings -> reflected in /api/status and /api/i18n.
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/settings",
        headers=_auth_headers(web_env),
        body=json.dumps({"language": "fr"}).encode(),
    )
    assert st == 200
    updated = json.loads(body)
    assert updated["language"] == "fr"
    assert updated["resolved_language"] == "fr"

    st, _, status_body = _raw_request(
        port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    status_json = json.loads(status_body)
    assert status_json["language"] == "fr"
    assert status_json["resolved_language"] == "fr"

    st, _, i18n_body = _raw_request(
        port, "GET", "/api/i18n", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert json.loads(i18n_body)["language"] == "fr"

    # Invalid language rejected cleanly with 400 + Connection: close.
    st, hdrs, _ = _raw_request(
        port,
        "POST",
        "/api/settings",
        headers=_auth_headers(web_env),
        body=json.dumps({"language": "xx"}).encode(),
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"


def test_monitor_preview_mirrors_frame_and_draws_color_coded_boxes_only() -> None:
    """Zero-cost live monitor preview mirrors frame & boxes without mutating clean_frame."""
    from face_lock.web.controller import _annotate_monitor_preview

    clean = np.zeros((60, 100, 3), dtype=np.uint8)
    clean[:, 0, :] = 255  # white marker on raw left column (x=0)
    clean_copy = clean.copy()

    # Raw detection box at left=10..right=30 -> mirrored x spans 70..90.
    annotated = _annotate_monitor_preview(
        clean,
        detections=(((10, 30, 40, 10), True), ((15, 60, 45, 50), False)),
    )
    # Original clean frame MUST remain untouched & unmirrored for raw snapshots.
    np.testing.assert_array_equal(clean, clean_copy)
    # Left marker moved to right edge (x=99) -> frame was mirrored.
    assert tuple(int(c) for c in annotated[0, 99]) == (255, 255, 255)
    # Owner box drawn in emerald BGR (129, 185, 16) at mirrored x=70, y=10.
    assert tuple(int(c) for c in annotated[10, 70]) == (129, 185, 16)
    # Unknown box drawn in red BGR (68, 68, 239) at mirrored x=40, y=15.
    assert tuple(int(c) for c in annotated[15, 40]) == (68, 68, 239)


def test_cameras_endpoint_caching_refresh_host_guard_and_live_hot_switching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/cameras caching/refresh/Host guard + POST /api/settings camera_index hot-switch."""
    for var in (ENV_TG_TOKEN, ENV_TG_CHAT_ID):
        monkeypatch.delenv(var, raising=False)

    open_counts: dict[int, int] = {}
    active_by_index: dict[int, int] = {}
    double_opened: list[int] = []
    cam_lock = threading.Lock()

    class _IndexedCamera:
        def __init__(self, index: int, *, opened: bool, width: int, height: int) -> None:
            self._index = index
            self._opened = opened
            self._width = width
            self._height = height
            self._released = False
            if opened:
                with cam_lock:
                    open_counts[index] = open_counts.get(index, 0) + 1
                    active_by_index[index] = active_by_index.get(index, 0) + 1
                    if active_by_index[index] > 1:
                        double_opened.append(index)

        def isOpened(self) -> bool:
            return self._opened and not self._released

        def get(self, prop_id: int) -> float:
            if prop_id == 3:
                return float(self._width)
            if prop_id == 4:
                return float(self._height)
            return 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self.isOpened():
                return False, None
            return True, np.full((self._height, self._width, 3), 100, dtype=np.uint8)

        def release(self) -> None:
            if self._opened and not self._released:
                self._released = True
                with cam_lock:
                    active_by_index[self._index] = max(0, active_by_index.get(self._index, 1) - 1)

    available_specs = {0: (640, 480), 1: (1280, 720)}

    def camera_factory(index: int) -> _IndexedCamera:
        if index in available_specs:
            w, h = available_specs[index]
            return _IndexedCamera(index, opened=True, width=w, height=h)
        return _IndexedCamera(index, opened=False, width=0, height=0)

    recognizer = _FakeRecognizer()
    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=recognizer,  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=camera_factory,
        annotate_preview=False,
    )
    server = create_web_server(controller, port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    env = {
        "port": server.bound_port,
        "csrf": server.csrf_token,
        "session": server.session_token,
    }
    port = server.bound_port

    try:
        # 1. Host guard rejects DNS rebinding with 403 + Connection: close.
        st, hdrs, _ = _raw_request(
            port, "GET", "/api/cameras", headers={"Host": f"evil.example:{port}"}
        )
        assert st == 403
        assert hdrs.get("connection", "").lower() == "close"

        # 2. First GET /api/cameras probes once and returns security headers.
        st, hdrs, body = _raw_request(
            port, "GET", "/api/cameras", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st == 200
        assert hdrs["cache-control"] == "private, no-store"
        assert hdrs["cross-origin-resource-policy"] == "same-origin"
        data = json.loads(body)
        assert data["selected_index"] == 0
        assert [c["index"] for c in data["cameras"]] == [0, 1]
        opens_after_first = dict(open_counts)

        # 3. Second GET /api/cameras (no refresh) serves cache with ZERO hardware probing!
        st, _, body = _raw_request(
            port, "GET", "/api/cameras", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st == 200
        assert dict(open_counts) == opens_after_first

        # 4. GET /api/cameras?refresh=1 re-probes and picks up newly plugged camera 2.
        available_specs[2] = (1920, 1080)
        st, _, body = _raw_request(
            port, "GET", "/api/cameras?refresh=1", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st == 200
        refreshed = json.loads(body)
        assert [c["index"] for c in refreshed["cameras"]] == [0, 1, 2]

        # 5. Reject invalid camera_index values with 400 + Connection: close.
        for bad_val in (-1, 16, True, "1", 1.5):
            st, hdrs, _ = _raw_request(
                port,
                "POST",
                "/api/settings",
                headers=_auth_headers(env),
                body=json.dumps({"camera_index": bad_val}).encode(),
            )
            assert st == 400, f"Expected 400 for camera_index={bad_val!r}, got {st}"
            assert hdrs.get("connection", "").lower() == "close"

        # 6. Active enrollment: refresh skips active index 0, and hot-switching to 1
        #    closes index 0 first without double-opening!
        st, _, _ = _raw_request(
            port, "POST", "/api/enrollment/start", headers=_auth_headers(env), body=b"{}"
        )
        assert st == 200
        opens_of_0_before = open_counts.get(0, 0)

        st, _, body = _raw_request(
            port, "GET", "/api/cameras?refresh=1", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st == 200
        assert open_counts.get(0, 0) == opens_of_0_before  # Active index 0 NOT re-opened!

        st, _, body = _raw_request(
            port,
            "POST",
            "/api/settings",
            headers=_auth_headers(env),
            body=json.dumps({"camera_index": 1}).encode(),
        )
        assert st == 200
        assert json.loads(body)["camera_index"] == 1
        assert active_by_index.get(0, 0) == 0
        assert active_by_index.get(1, 0) == 1

        # Cancel enrollment, save mock encodings, arm, and hot-switch armed monitor to index 2!
        st, _, _ = _raw_request(
            port, "POST", "/api/enrollment/cancel", headers=_auth_headers(env), body=b"{}"
        )
        assert st == 200
        from face_lock.storage import save_encodings

        save_encodings([recognizer.owner_vec.copy()], path=tmp_path / "encodings.npz")
        st, _, arm_body = _raw_request(
            port, "POST", "/api/arm", headers=_auth_headers(env), body=b"{}"
        )
        assert st == 200
        assert json.loads(arm_body)["armed"] is True

        # Wait briefly for monitor grabber to open camera 1, then hot-switch to camera 2.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and active_by_index.get(1, 0) == 0:
            time.sleep(0.02)
        assert active_by_index.get(1, 0) == 1

        st, _, body = _raw_request(
            port,
            "POST",
            "/api/settings",
            headers=_auth_headers(env),
            body=json.dumps({"camera_index": 2}).encode(),
        )
        assert st == 200
        assert json.loads(body)["camera_index"] == 2

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and active_by_index.get(2, 0) == 0:
            time.sleep(0.02)
        assert active_by_index.get(1, 0) == 0
        assert active_by_index.get(2, 0) == 1

        st, _, status_body = _raw_request(
            port, "GET", "/api/status", headers={"Host": f"127.0.0.1:{port}"}
        )
        assert st == 200
        assert json.loads(status_body)["armed"] is True
        assert double_opened == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        controller.shutdown()


def test_single_snapshot_delete_endpoint_and_security_guards(web_env: dict[str, Any]) -> None:
    """DELETE /api/snapshots/<filename>: happy path, 404, traversal/symlink, and CSRF/session."""
    port = web_env["port"]
    snaps_dir: Path = web_env["tmp_path"] / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)

    snap1 = "intruder_20261222_100001_111111.jpg"
    snap2 = "intruder_20261222_100002_222222.jpg"
    (snaps_dir / snap1).write_bytes(b"\xff\xd8ONE\xff\xd9")
    (snaps_dir / snap2).write_bytes(b"\xff\xd8TWO\xff\xd9")

    outside = web_env["tmp_path"] / "keep_me.txt"
    outside.write_text("do not delete", encoding="utf-8")
    symlink_name = "intruder_20261222_100003_333333.jpg"
    try:
        (snaps_dir / symlink_name).symlink_to(outside)
        has_symlink = True
    except OSError:
        has_symlink = False

    # 1. Security guards on DELETE /api/snapshots/<filename> -> 403 + Connection: close.
    # Bad Host
    st, hdrs, _ = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{snap1}",
        headers={**_auth_headers(web_env, json_ct=False), "Host": f"evil.example:{port}"},
    )
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"

    # Bad CSRF
    st, hdrs, _ = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{snap1}",
        headers=_auth_headers(web_env, csrf="bad-csrf", json_ct=False),
    )
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"

    # Missing session cookie
    no_cookie = _auth_headers(web_env, json_ct=False)
    del no_cookie["Cookie"]
    st, hdrs, _ = _raw_request(port, "DELETE", f"/api/snapshots/{snap1}", headers=no_cookie)
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"

    # Cross-origin Origin
    bad_origin = _auth_headers(web_env, json_ct=False)
    bad_origin["Origin"] = "http://attacker.example"
    st, hdrs, _ = _raw_request(port, "DELETE", f"/api/snapshots/{snap1}", headers=bad_origin)
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"
    assert (snaps_dir / snap1).is_file()

    # 2. Path traversal and invalid filenames rejected with 400 + Connection: close.
    for bad_path in (
        "/api/snapshots/..%2Fkeep_me.txt",
        "/api/snapshots/../../etc/passwd",
        "/api/snapshots/bad_name.jpg",
        "/api/snapshots/sub%2Fintruder_20261222_100001_111111.jpg",
        "/api/snapshots/",
    ):
        st, hdrs, _ = _raw_request(
            port, "DELETE", bad_path, headers=_auth_headers(web_env, json_ct=False)
        )
        assert st == 400, f"Expected 400 for DELETE {bad_path}, got {st}"
        assert hdrs.get("connection", "").lower() == "close"
    assert outside.is_file()

    # Symlink rejected cleanly without unlinking target.
    if has_symlink:
        st, hdrs, _ = _raw_request(
            port,
            "DELETE",
            f"/api/snapshots/{symlink_name}",
            headers=_auth_headers(web_env, json_ct=False),
        )
        assert st == 404
        assert hdrs.get("connection", "").lower() == "close"
        assert outside.is_file()

    # 3. Missing valid filename -> 404 + Connection: close.
    st, hdrs, _ = _raw_request(
        port,
        "DELETE",
        "/api/snapshots/intruder_20261222_999999_999999.jpg",
        headers=_auth_headers(web_env, json_ct=False),
    )
    assert st == 404
    assert hdrs.get("connection", "").lower() == "close"

    # 4. Happy path deletes exactly snap1 and reports remaining=1.
    st, _, body = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{snap1}",
        headers=_auth_headers(web_env, json_ct=False),
    )
    assert st == 200
    assert json.loads(body) == {"ok": True, "deleted": snap1, "remaining": 1}
    assert not (snaps_dir / snap1).exists()
    assert (snaps_dir / snap2).is_file()


def test_bulk_snapshot_delete_endpoint_validation_and_guards(web_env: dict[str, Any]) -> None:
    """POST /api/snapshots/delete: bulk delete, validation, caps, and CSRF/session guards."""
    port = web_env["port"]
    snaps_dir: Path = web_env["tmp_path"] / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)

    snap1 = "intruder_20261222_110001_111111.jpg"
    snap2 = "intruder_20261222_110002_222222.jpg"
    snap3 = "intruder_20261222_110003_333333.jpg"
    missing_snap = "intruder_20261222_110004_444444.jpg"
    for name in (snap1, snap2, snap3):
        (snaps_dir / name).write_bytes(b"\xff\xd8DATA\xff\xd9")

    # 1. Security guards (missing session cookie, bad CSRF, bad Origin) -> 403 + Connection: close.
    no_cookie = _auth_headers(web_env)
    del no_cookie["Cookie"]
    st, hdrs, _ = _raw_request(
        port,
        "POST",
        "/api/snapshots/delete",
        headers=no_cookie,
        body=json.dumps({"filenames": [snap1]}).encode(),
    )
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"

    st, hdrs, _ = _raw_request(
        port,
        "POST",
        "/api/snapshots/delete",
        headers=_auth_headers(web_env, csrf="wrong"),
        body=json.dumps({"filenames": [snap1]}).encode(),
    )
    assert st == 403
    assert hdrs.get("connection", "").lower() == "close"

    # Non-JSON Content-Type -> 415 + Connection: close.
    bad_ct = _auth_headers(web_env, json_ct=False)
    bad_ct["Content-Type"] = "text/plain"
    st, hdrs, _ = _raw_request(
        port,
        "POST",
        "/api/snapshots/delete",
        headers=bad_ct,
        body=json.dumps({"filenames": [snap1]}).encode(),
    )
    assert st == 415
    assert hdrs.get("connection", "").lower() == "close"

    # 2. Invalid payloads rejected with 400 + Connection: close without deleting anything!
    for bad_body in (
        {"filenames": []},
        {"filenames": "not-a-list"},
        {"filenames": [snap1, "../secret.txt"]},
        {"filenames": [snap1, 123]},
        {"filenames": [snap1, "bad_name.jpg"]},
        {
            "filenames": [
                f"intruder_20261222_120000_{i:06d}.jpg" for i in range(201)
            ]
        },
    ):
        st, hdrs, _ = _raw_request(
            port,
            "POST",
            "/api/snapshots/delete",
            headers=_auth_headers(web_env),
            body=json.dumps(bad_body).encode(),
        )
        assert st == 400, f"Expected 400 for {bad_body!r}, got {st}"
        assert hdrs.get("connection", "").lower() == "close"

    # All 3 files MUST still exist because validation runs before any unlink.
    assert all((snaps_dir / name).is_file() for name in (snap1, snap2, snap3))

    # 3. Happy path: deletes snap1 & snap2, ignores missing_snap & duplicates, leaves snap3.
    st, _, body = _raw_request(
        port,
        "POST",
        "/api/snapshots/delete",
        headers=_auth_headers(web_env),
        body=json.dumps({"filenames": [snap1, snap2, snap1, missing_snap]}).encode(),
    )
    assert st == 200
    assert json.loads(body) == {
        "ok": True,
        "deleted": [snap1, snap2],
        "deleted_count": 2,
        "remaining": 1,
    }
    assert not (snaps_dir / snap1).exists()
    assert not (snaps_dir / snap2).exists()
    assert (snaps_dir / snap3).is_file()


def test_collision_suffixed_snapshots_listed_served_and_deleted(web_env: dict[str, Any]) -> None:
    """P2: snapshots with SnapshotStore's _001 collision suffix work across all routes."""
    port = web_env["port"]
    snaps_dir: Path = web_env["tmp_path"] / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)

    snap_a = "intruder_20261222_120000_123456_001.jpg"
    snap_b = "intruder_20261222_120000_123456_002.jpg"
    (snaps_dir / snap_a).write_bytes(b"\xff\xd8COLLISION_A\xff\xd9")
    (snaps_dir / snap_b).write_bytes(b"\xff\xd8COLLISION_B\xff\xd9")

    st, _, body = _raw_request(
        port, "GET", "/api/snapshots", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    listed = [s["filename"] for s in json.loads(body)["snapshots"]]
    assert listed == [snap_b, snap_a]

    st, hdrs, body = _raw_request(
        port, "GET", f"/api/snapshots/{snap_a}", headers={"Host": f"127.0.0.1:{port}"}
    )
    assert st == 200
    assert hdrs["content-type"] == "image/jpeg"
    assert body == b"\xff\xd8COLLISION_A\xff\xd9"

    st, _, body = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{snap_a}",
        headers=_auth_headers(web_env, json_ct=False),
    )
    assert st == 200
    assert json.loads(body) == {"ok": True, "deleted": snap_a, "remaining": 1}

    st, _, body = _raw_request(
        port,
        "POST",
        "/api/snapshots/delete",
        headers=_auth_headers(web_env),
        body=json.dumps({"filenames": [snap_b]}).encode(),
    )
    assert st == 200
    assert json.loads(body) == {
        "ok": True,
        "deleted": [snap_b],
        "deleted_count": 1,
        "remaining": 0,
    }


def test_stop_monitor_timeout_returns_409_and_preserves_engine_single_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1: _stop_monitor_locked() timeout must return 409 and keep _engine intact."""
    from types import SimpleNamespace

    from face_lock.state_machine import EngineState

    for var in (ENV_TG_TOKEN, ENV_TG_CHAT_ID):
        monkeypatch.delenv(var, raising=False)

    camera_opens: list[int] = []

    class _StuckEngine:
        def __init__(self) -> None:
            self.stop_calls = 0

        def get_status(self) -> Any:
            return SimpleNamespace(
                running=True,
                state=EngineState.ARMED,
                paused_for_lock=False,
                unknown_streak=0,
                last_lock_reason=None,
                last_lock_time=None,
                last_error="",
            )

        def stop(self, timeout: float = 5.0) -> None:
            self.stop_calls += 1  # Simulates worker thread still alive after timeout.

        def get_active_camera_info(self) -> tuple[int, tuple[int, int] | None]:
            return (0, (640, 480))

        def get_latest_frame_and_detections(self) -> tuple[Any, tuple[Any, ...]]:
            return (None, ())

    def fake_camera_factory(idx: int) -> _FakeCamera:
        camera_opens.append(idx)
        return _FakeCamera(opened=True)

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=_FakeRecognizer(),  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=fake_camera_factory,
        annotate_preview=False,
    )
    stuck = _StuckEngine()
    controller._engine = stuck  # type: ignore[assignment]

    server = create_web_server(controller, port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    env = {
        "port": server.bound_port,
        "csrf": server.csrf_token,
        "session": server.session_token,
    }
    port = server.bound_port

    try:
        # 1. start_enrollment() -> 409 + Connection: close, keeps _engine, opens ZERO cameras!
        st, hdrs, _ = _raw_request(
            port, "POST", "/api/enrollment/start", headers=_auth_headers(env), body=b"{}"
        )
        assert st == 409
        assert hdrs.get("connection", "").lower() == "close"
        assert controller._engine is stuck
        assert camera_opens == []

        # 2. disarm() -> 409 + preserves _engine.
        st, hdrs, _ = _raw_request(
            port, "POST", "/api/disarm", headers=_auth_headers(env), body=b"{}"
        )
        assert st == 409
        assert hdrs.get("connection", "").lower() == "close"
        assert controller._engine is stuck

        # 3. camera_index switch -> 409 + preserves _engine + does NOT mutate config.json!
        st, hdrs, _ = _raw_request(
            port,
            "POST",
            "/api/settings",
            headers=_auth_headers(env),
            body=json.dumps({"camera_index": 1}).encode(),
        )
        assert st == 409
        assert hdrs.get("connection", "").lower() == "close"
        assert controller._engine is stuck
        assert controller.get_public_config()["camera_index"] == 0
        assert camera_opens == []
        assert stuck.stop_calls == 3

        # 4. shutdown() uses force_clear=True and completes cleanly without raising.
        controller.shutdown()
        assert controller._engine is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        controller.shutdown()


def test_concurrent_enrollment_capture_serialized_and_stale_gen_rejected(
    web_env: dict[str, Any],
) -> None:
    """P1: concurrent captures serialize encode calls & reject stale-generation sessions."""
    port = web_env["port"]
    recognizer: _FakeRecognizer = web_env["recognizer"]
    controller: FaceLockController = web_env["controller"]

    st, _, _ = _raw_request(
        port, "POST", "/api/enrollment/start", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200

    # Part 1: Two concurrent captures must NEVER run encode_faces_rgb() concurrently.
    encode_lock = threading.Lock()
    active_encodes = 0
    max_concurrent_encodes = 0
    orig_encode = recognizer.encode_faces_rgb

    def serialized_probe_encode(rgb_frame: np.ndarray, locations: Any) -> list[np.ndarray]:
        nonlocal active_encodes, max_concurrent_encodes
        with encode_lock:
            active_encodes += 1
            max_concurrent_encodes = max(max_concurrent_encodes, active_encodes)
        time.sleep(0.06)
        try:
            return orig_encode(rgb_frame, locations)
        finally:
            with encode_lock:
                active_encodes -= 1

    recognizer.encode_faces_rgb = serialized_probe_encode  # type: ignore[method-assign]
    recognizer.pose_yaw = 0.0

    results: list[int] = []

    def do_capture() -> None:
        code, _, _ = _raw_request(
            port,
            "POST",
            "/api/enrollment/capture",
            headers=_auth_headers(web_env),
            body=json.dumps({"angle": "center"}).encode(),
        )
        results.append(code)

    t1 = threading.Thread(target=do_capture, daemon=True)
    t2 = threading.Thread(target=do_capture, daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert results == [200, 200]
    assert max_concurrent_encodes == 1

    # Part 2: Camera hot-switch mid-capture increments _enrollment_gen and rejects stale capture!
    entered_encode = threading.Event()
    release_encode = threading.Event()

    def blocking_encode(rgb_frame: np.ndarray, locations: Any) -> list[np.ndarray]:
        entered_encode.set()
        release_encode.wait(timeout=5.0)
        return orig_encode(rgb_frame, locations)

    recognizer.encode_faces_rgb = blocking_encode  # type: ignore[method-assign]
    recognizer.pose_yaw = -0.15  # Matches "left"

    stale_result: list[tuple[int, dict[str, Any]]] = []

    def do_stale_capture() -> None:
        code, hdrs, body = _raw_request(
            port,
            "POST",
            "/api/enrollment/capture",
            headers=_auth_headers(web_env),
            body=json.dumps({"angle": "left"}).encode(),
        )
        stale_result.append((code, {"conn": hdrs.get("connection", ""), "body": json.loads(body)}))

    t_stale = threading.Thread(target=do_stale_capture, daemon=True)
    t_stale.start()
    try:
        assert entered_encode.wait(timeout=3.0)
        # Hot-switch camera while capture is mid-encoding -> must NOT block & bumps generation!
        st_switch, _, _ = _raw_request(
            port,
            "POST",
            "/api/settings",
            headers=_auth_headers(web_env),
            body=json.dumps({"camera_index": 1}).encode(),
        )
        assert st_switch == 200
        release_encode.set()
        t_stale.join(timeout=5.0)
    finally:
        release_encode.set()
        t_stale.join(timeout=3.0)

    assert len(stale_result) == 1
    assert stale_result[0][0] == 409
    assert stale_result[0][1]["conn"].lower() == "close"
    # Fresh session after camera switch must have zero stale encodings or baseline_yaw!
    enr = controller.get_status()["enrollment"]
    assert enr["active"] is True
    assert enr["captured_count"] == 0
    assert enr["baseline_yaw"] is None


def test_camera_switch_open_failure_rolls_back_config_and_notifies_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: failing camera_index switch returns 503, preserves config.json, and notifies tray."""
    from face_lock.config import load_config
    from face_lock.storage import save_encodings

    for var in (ENV_TG_TOKEN, ENV_TG_CHAT_ID):
        monkeypatch.delenv(var, raising=False)

    status_notifications: list[dict[str, Any]] = []
    config_path = tmp_path / "config.json"

    def camera_factory(index: int) -> _FakeCamera:
        return _FakeCamera(opened=(index == 0))

    recognizer = _FakeRecognizer()
    controller_holder: list[FaceLockController] = []

    def on_status_change() -> None:
        if controller_holder:
            status_notifications.append(controller_holder[0].get_status())

    controller = FaceLockController(
        config_path=config_path,
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=recognizer,  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=camera_factory,
        on_status_change=on_status_change,
        annotate_preview=False,
    )
    controller_holder.append(controller)

    server = create_web_server(controller, port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    env = {
        "port": server.bound_port,
        "csrf": server.csrf_token,
        "session": server.session_token,
    }
    port = server.bound_port

    try:
        # Persist initial working config (camera_index=0) and start enrollment.
        st, _, _ = _raw_request(
            port,
            "POST",
            "/api/settings",
            headers=_auth_headers(env),
            body=json.dumps({"tolerance": 0.52}).encode(),
        )
        assert st == 200
        st, _, _ = _raw_request(
            port, "POST", "/api/enrollment/start", headers=_auth_headers(env), body=b"{}"
        )
        assert st == 200
        status_notifications.clear()

        # Attempt hot-switch to broken camera 5 -> 503 + Connection: close.
        st, hdrs, _ = _raw_request(
            port,
            "POST",
            "/api/settings",
            headers=_auth_headers(env),
            body=json.dumps({"camera_index": 5}).encode(),
        )
        assert st == 503
        assert hdrs.get("connection", "").lower() == "close"

        # Both in-memory config and on-disk config.json MUST remain at camera_index == 0!
        assert controller.get_public_config()["camera_index"] == 0
        assert load_config(config_path).camera_index == 0
        # Status listener (async notifier thread) MUST be notified with enrolling == False.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not any(
            snap["enrolling"] is False and snap["state"] == "disarmed"
            for snap in status_notifications
        ):
            time.sleep(0.01)
        assert status_notifications
        assert status_notifications[-1]["enrolling"] is False
        assert status_notifications[-1]["state"] == "disarmed"

        # Now arm monitoring on camera 0 and try switching to broken camera 5 -> 503 + rollback.
        save_encodings([recognizer.owner_vec.copy()], path=tmp_path / "encodings.npz")
        st, _, _ = _raw_request(
            port, "POST", "/api/arm", headers=_auth_headers(env), body=b"{}"
        )
        assert st == 200
        # Drain any pending arm notification before triggering the failed switch.
        time.sleep(0.05)
        status_notifications.clear()

        st, hdrs, _ = _raw_request(
            port,
            "POST",
            "/api/settings",
            headers=_auth_headers(env),
            body=json.dumps({"camera_index": 5}).encode(),
        )
        assert st == 503
        assert hdrs.get("connection", "").lower() == "close"
        assert controller.get_public_config()["camera_index"] == 0
        assert load_config(config_path).camera_index == 0
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not any(
            snap["armed"] is False for snap in status_notifications
        ):
            time.sleep(0.01)
        assert status_notifications
        assert status_notifications[-1]["armed"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        controller.shutdown()


def test_no_abba_or_stop_deadlock_with_synchronous_tray_status_listener(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1: monitor CAMERA_ERROR/state events + concurrent get_status/disarm/stop never deadlock."""
    from face_lock.storage import save_encodings

    for var in (ENV_TG_TOKEN, ENV_TG_CHAT_ID):
        monkeypatch.delenv(var, raising=False)

    enc_path = tmp_path / "encodings.npz"
    save_encodings([np.zeros(128, dtype=np.float64)], path=enc_path)

    class _FailingReadCamera:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            return False, None

        def release(self) -> None:
            self.released = True

    listener_calls = 0
    listener_lock = threading.Lock()
    controller_ref: list[FaceLockController] = []

    def tray_like_listener() -> None:
        nonlocal listener_calls
        with listener_lock:
            listener_calls += 1
            call_num = listener_calls
        # First call raises to prove the notifier thread survives listener exceptions.
        if call_num == 1:
            raise RuntimeError("transient tray UI glitch")
        if controller_ref:
            _ = controller_ref[0].get_status()
            time.sleep(0.005)

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=enc_path,
        snapshots_dir=tmp_path / "snapshots",
        recognizer=_FakeRecognizer(),  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=lambda _idx: _FailingReadCamera(),
        on_status_change=tray_like_listener,
        annotate_preview=False,
    )
    controller_ref.append(controller)

    errors: list[Exception] = []
    stop_readers = threading.Event()

    def status_poller() -> None:
        while not stop_readers.is_set():
            try:
                _ = controller.get_status()
            except Exception as exc:
                errors.append(exc)
            time.sleep(0.002)

    poller = threading.Thread(target=status_poller, daemon=True)
    poller.start()
    started = time.monotonic()
    try:
        # Rapidly arm (triggers failing camera -> CAMERA_ERROR events) and disarm/re-arm.
        for _ in range(3):
            controller.arm()
            time.sleep(0.08)
            controller.disarm()
    finally:
        stop_readers.set()
        poller.join(timeout=2.0)
        controller.shutdown()

    elapsed = time.monotonic() - started
    assert errors == []
    assert elapsed < 2.0, f"Expected fast deadlock-free completion, took {elapsed:.2f}s"
    assert listener_calls >= 2
    assert controller._notify_thread is None


def test_enrollment_preview_skips_detection_immediately_when_capture_lock_held(
    web_env: dict[str, Any],
) -> None:
    """P1: get_preview_jpeg() returns immediately without dlib detection if _capture_lock held."""
    port = web_env["port"]
    controller: FaceLockController = web_env["controller"]
    recognizer: _FakeRecognizer = web_env["recognizer"]

    st, _, _ = _raw_request(
        port, "POST", "/api/enrollment/start", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200

    detect_calls = 0
    landmark_calls = 0
    orig_detect = recognizer.detect_locations_rgb
    orig_landmarks = recognizer.detect_landmarks_rgb

    def spy_detect(rgb_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        nonlocal detect_calls
        detect_calls += 1
        return orig_detect(rgb_frame)

    def spy_landmarks(
        rgb_frame: np.ndarray, face_locations: Any = None, model: str = "large"
    ) -> list[dict[str, list[tuple[int, int]]]]:
        nonlocal landmark_calls
        landmark_calls += 1
        return orig_landmarks(rgb_frame, face_locations=face_locations, model=model)

    recognizer.detect_locations_rgb = spy_detect  # type: ignore[method-assign]
    recognizer.detect_landmarks_rgb = spy_landmarks  # type: ignore[method-assign]

    # Hold _capture_lock (simulating active capture_enrollment_angle()).
    with controller._capture_lock:
        t0 = time.monotonic()
        st, hdrs, body = _raw_request(
            port, "GET", "/api/preview.jpg", headers={"Host": f"127.0.0.1:{port}"}
        )
        elapsed = time.monotonic() - t0

    assert st == 200
    assert hdrs["content-type"] == "image/jpeg"
    assert body.startswith(b"\xff\xd8")
    assert elapsed < 1.0
    assert detect_calls == 0
    assert landmark_calls == 0


def test_api_get_rejects_cross_site_and_foreign_origin_headers(
    web_env: dict[str, Any],
) -> None:
    """P2: GET /api/* rejects Sec-Fetch-Site: cross-site and foreign Origin with 403 + close."""
    port = web_env["port"]
    snaps_dir: Path = web_env["tmp_path"] / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)
    snap_name = "intruder_20261222_140000_123456.jpg"
    (snaps_dir / snap_name).write_bytes(b"\xff\xd8SNAP\xff\xd9")

    api_paths = (
        "/api/cameras?refresh=1",
        "/api/preview.jpg",
        "/api/status",
        "/api/i18n",
        "/api/snapshots",
        f"/api/snapshots/{snap_name}",
    )

    for path in api_paths:
        # Cross-site & cross-port same-site Sec-Fetch-Site -> 403 + Connection: close.
        for sfs in ("cross-site", "Cross-Site", "CROSS-SITE", "same-site", "Same-Site"):
            st, hdrs, _ = _raw_request(
                port,
                "GET",
                path,
                headers={"Host": f"127.0.0.1:{port}", "Sec-Fetch-Site": sfs},
            )
            assert st == 403, f"Expected 403 for {path} with Sec-Fetch-Site={sfs}, got {st}"
            assert hdrs.get("connection", "").lower() == "close"

        # Foreign Origin -> 403 + Connection: close.
        for bad_origin in (
            "http://evil.example",
            "https://attacker.test",
            "null",
            "http://127.0.0.1:1",
        ):
            st, hdrs, _ = _raw_request(
                port,
                "GET",
                path,
                headers={"Host": f"127.0.0.1:{port}", "Origin": bad_origin},
            )
            assert st == 403, f"Expected 403 for {path} with Origin={bad_origin}, got {st}"
            assert hdrs.get("connection", "").lower() == "close"

    # Legitimate same-origin, none, own Origin, and headerless requests continue working.
    for extra in (
        {},
        {"Sec-Fetch-Site": "same-origin"},
        {"Sec-Fetch-Site": "none"},
        {"Origin": f"http://127.0.0.1:{port}"},
        {"Origin": f"http://localhost:{port}"},
    ):
        headers = {"Host": f"127.0.0.1:{port}", **extra}
        st, _, _ = _raw_request(port, "GET", "/api/status", headers=headers)
        assert st == 200
        st, _, _ = _raw_request(port, "GET", "/api/preview.jpg", headers=headers)
        assert st == 204


def test_delete_with_body_rejected_with_400_and_connection_close(
    web_env: dict[str, Any],
) -> None:
    """P3: DELETE with unexpected request body returns 400 + Connection: close (no desync)."""
    port = web_env["port"]
    snaps_dir: Path = web_env["tmp_path"] / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)
    snap_name = "intruder_20261222_150000_123456.jpg"
    (snaps_dir / snap_name).write_bytes(b"\xff\xd8KEEP\xff\xd9")

    # 1. DELETE with Content-Length > 0 -> 400 + Connection: close; file untouched.
    st, hdrs, _ = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{snap_name}",
        headers=_auth_headers(web_env, json_ct=False),
        body=b"unexpected-body",
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert (snaps_dir / snap_name).is_file()

    # 2. DELETE with Transfer-Encoding: chunked -> 400 + Connection: close; file untouched.
    chunked_headers = _auth_headers(web_env, json_ct=False)
    chunked_headers["Transfer-Encoding"] = "chunked"
    st, hdrs, _ = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{snap_name}",
        headers=chunked_headers,
        body=b"0\r\n\r\n",
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert (snaps_dir / snap_name).is_file()

    # 3. DELETE with explicit Content-Length: 0 still succeeds cleanly.
    zero_cl_headers = _auth_headers(web_env, json_ct=False)
    zero_cl_headers["Content-Length"] = "0"
    st, _, body = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{snap_name}",
        headers=zero_cl_headers,
    )
    assert st == 200
    assert json.loads(body)["ok"] is True
    assert not (snaps_dir / snap_name).exists()


def test_snapshot_filename_rejects_trailing_newline(web_env: dict[str, Any]) -> None:
    """P3: \\Z anchor on SNAPSHOT_FILENAME_RE rejects trailing newline characters."""
    from face_lock.web.controller import SNAPSHOT_FILENAME_RE

    port = web_env["port"]
    valid_name = "intruder_20261222_160000_123456.jpg"
    snaps_dir: Path = web_env["tmp_path"] / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)
    (snaps_dir / valid_name).write_bytes(b"\xff\xd8DATA\xff\xd9")

    assert SNAPSHOT_FILENAME_RE.match(valid_name) is not None
    assert SNAPSHOT_FILENAME_RE.match(f"{valid_name}\n") is None
    assert SNAPSHOT_FILENAME_RE.fullmatch(f"{valid_name}\n") is None
    assert FaceLockController._is_valid_snapshot_filename(f"{valid_name}\n") is False

    # HTTP GET, DELETE, and bulk POST all reject filename with trailing newline (%0A / \n).
    st, hdrs, _ = _raw_request(
        port,
        "GET",
        f"/api/snapshots/{valid_name}%0A",
        headers={"Host": f"127.0.0.1:{port}"},
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    st, hdrs, _ = _raw_request(
        port,
        "DELETE",
        f"/api/snapshots/{valid_name}%0A",
        headers=_auth_headers(web_env, json_ct=False),
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    st, hdrs, _ = _raw_request(
        port,
        "POST",
        "/api/snapshots/delete",
        headers=_auth_headers(web_env),
        body=json.dumps({"filenames": [f"{valid_name}\n"]}).encode(),
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert (snaps_dir / valid_name).is_file()


def test_start_enrollment_camera_failure_cleans_up_state_and_notifies_tray(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1: start_enrollment() open failure clears _enrolling, bumps gen, resets poses & notifies."""
    from face_lock.storage import save_encodings
    from face_lock.web.controller import ControllerError

    for var in (ENV_TG_TOKEN, ENV_TG_CHAT_ID):
        monkeypatch.delenv(var, raising=False)

    camera_open_ok = [True]
    status_notifications: list[dict[str, Any]] = []
    controller_holder: list[FaceLockController] = []

    def on_status_change() -> None:
        if controller_holder:
            status_notifications.append(controller_holder[0].get_status())

    def camera_factory(_index: int) -> _FakeCamera:
        return _FakeCamera(opened=camera_open_ok[0])

    recognizer = _FakeRecognizer()
    enc_path = tmp_path / "encodings.npz"
    save_encodings([recognizer.owner_vec.copy()], path=enc_path)

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=enc_path,
        snapshots_dir=tmp_path / "snapshots",
        recognizer=recognizer,  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=camera_factory,
        on_status_change=on_status_change,
        annotate_preview=False,
    )
    controller_holder.append(controller)

    try:
        # Scenario A: Already enrolling with a captured pose -> restart fails with 503.
        controller.start_enrollment()
        recognizer.pose_yaw = 0.02
        cap_res = controller.capture_enrollment_angle("center")
        assert cap_res["accepted"] is True
        assert cap_res["captured_count"] == 1
        assert cap_res["baseline_yaw"] is not None
        prev_gen = controller._enrollment_gen

        time.sleep(0.05)
        status_notifications.clear()
        camera_open_ok[0] = False

        with pytest.raises(ControllerError) as exc_info:
            controller.start_enrollment()
        assert exc_info.value.status_code == 503

        # Enrollment state MUST be completely cleaned up (never wedged _enrolling=True).
        assert controller._enrolling is False
        assert controller._enrollment_gen > prev_gen
        st_after_a = controller.get_status()
        assert st_after_a["enrolling"] is False
        assert st_after_a["state"] == "disarmed"
        assert st_after_a["enrollment"]["active"] is False
        assert st_after_a["enrollment"]["captured_count"] == 0
        assert st_after_a["enrollment"]["baseline_yaw"] is None

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not any(
            snap["enrolling"] is False and snap["state"] == "disarmed"
            for snap in status_notifications
        ):
            time.sleep(0.01)
        assert status_notifications
        assert status_notifications[-1]["enrolling"] is False

        # Subsequent arm() succeeds with ZERO 409 once camera recovers!
        camera_open_ok[0] = True
        armed_status = controller.arm()
        assert armed_status["armed"] is True

        # Scenario B: Currently armed -> start_enrollment() stops monitor, open fails (503)
        # and fires status listener so tray transitions cleanly from ACTIVE to PAUSED.
        time.sleep(0.05)
        status_notifications.clear()
        camera_open_ok[0] = False

        with pytest.raises(ControllerError) as exc_info_b:
            controller.start_enrollment()
        assert exc_info_b.value.status_code == 503

        st_after_b = controller.get_status()
        assert st_after_b["armed"] is False
        assert st_after_b["running"] is False
        assert st_after_b["enrolling"] is False
        assert st_after_b["state"] == "disarmed"

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not any(
            snap["armed"] is False and snap["state"] == "disarmed"
            for snap in status_notifications
        ):
            time.sleep(0.01)
        assert status_notifications
        assert status_notifications[-1]["armed"] is False
        assert status_notifications[-1]["state"] == "disarmed"
    finally:
        controller.shutdown()


def test_get_cameras_serializes_probes_and_lifecycle_opens_without_blocking_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1: _camera_lock serializes list_cameras() and lifecycle opens while status stays free."""
    from face_lock.storage import save_encodings
    from face_lock.web import controller as controller_mod

    for var in (ENV_TG_TOKEN, ENV_TG_CHAT_ID):
        monkeypatch.delenv(var, raising=False)

    probe_lock = threading.Lock()
    probe_in_flight = 0
    max_probe_in_flight = 0
    probe_calls = 0
    probe_entered = threading.Event()
    release_probe = threading.Event()
    camera_open_events: list[tuple[str, int]] = []

    def spy_list_cameras(**kwargs: Any) -> list[dict[str, Any]]:
        nonlocal probe_in_flight, max_probe_in_flight, probe_calls
        with probe_lock:
            probe_in_flight += 1
            probe_calls += 1
            max_probe_in_flight = max(max_probe_in_flight, probe_in_flight)
        probe_entered.set()
        release_probe.wait(timeout=5.0)
        try:
            return [
                {"index": 0, "name": "Camera 1", "resolution": [640, 480], "active": False},
                {"index": 1, "name": "Camera 2", "resolution": [640, 480], "active": False},
            ]
        finally:
            with probe_lock:
                probe_in_flight -= 1

    monkeypatch.setattr(controller_mod, "list_cameras", spy_list_cameras)

    def spy_camera_factory(index: int) -> _FakeCamera:
        with probe_lock:
            # A lifecycle camera open must NEVER overlap with an active list_cameras() probe!
            assert probe_in_flight == 0, "Lifecycle camera open overlapped with list_cameras()!"
            camera_open_events.append(("open", index))
        return _FakeCamera(opened=True)

    recognizer = _FakeRecognizer()
    enc_path = tmp_path / "encodings.npz"
    save_encodings([recognizer.owner_vec.copy()], path=enc_path)

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=enc_path,
        snapshots_dir=tmp_path / "snapshots",
        recognizer=recognizer,  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=spy_camera_factory,
        annotate_preview=False,
    )

    try:
        # Part 1: Two concurrent refresh=True probes serialize (max_probe_in_flight == 1),
        # while get_status() returns immediately unblocked during the probe.
        results: list[dict[str, Any]] = []

        def do_refresh() -> None:
            results.append(controller.get_cameras(refresh=True))

        t1 = threading.Thread(target=do_refresh, daemon=True)
        t2 = threading.Thread(target=do_refresh, daemon=True)
        t1.start()
        assert probe_entered.wait(timeout=3.0)
        t2.start()

        # get_status() must NOT block while list_cameras() holds _camera_lock!
        t0 = time.monotonic()
        st = controller.get_status()
        assert st["state"] == "disarmed"
        assert (time.monotonic() - t0) < 0.5

        release_probe.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert len(results) == 2
        assert probe_calls == 2
        assert max_probe_in_flight == 1

        # Part 2: Cached get_cameras(refresh=False) returns immediately even if _camera_lock held.
        with controller._camera_lock:
            t0 = time.monotonic()
            cached = controller.get_cameras(refresh=False)
            assert (time.monotonic() - t0) < 0.5
            assert len(cached["cameras"]) == 2

        # Part 3: Lifecycle camera opens (start_enrollment, arm, camera_index switch) wait
        # cleanly for an in-progress probe to finish before opening hardware, while
        # get_status() stays unblocked the entire time.
        for op_name, op_fn in (
            ("start_enrollment", controller.start_enrollment),
            ("update_camera_index", lambda: controller.update_config({"camera_index": 1})),
            ("arm", lambda: (controller.cancel_enrollment(), controller.arm())),
        ):
            probe_entered.clear()
            release_probe.clear()
            op_done = threading.Event()
            op_errors: list[Exception] = []

            def run_op(
                fn: Any = op_fn,
                errs: list[Exception] = op_errors,
                done: threading.Event = op_done,
            ) -> None:
                try:
                    fn()
                except Exception as exc:
                    errs.append(exc)
                finally:
                    done.set()

            tp = threading.Thread(
                target=lambda: controller.get_cameras(refresh=True), daemon=True
            )
            tp.start()
            assert probe_entered.wait(timeout=3.0)

            to = threading.Thread(target=run_op, daemon=True)
            to.start()
            # Give the lifecycle thread a moment to block on _camera_lock (NOT _op_lock).
            time.sleep(0.04)
            assert not op_done.is_set(), f"{op_name} must serialize behind active probe"

            # get_status() remains completely unblocked even with probe + waiting lifecycle op!
            t0 = time.monotonic()
            _ = controller.get_status()
            assert (time.monotonic() - t0) < 0.5

            release_probe.set()
            tp.join(timeout=3.0)
            to.join(timeout=3.0)
            assert op_errors == [], f"{op_name} raised {op_errors}"
            assert op_done.is_set()

        assert max_probe_in_flight == 1
        assert len(camera_open_events) >= 3
    finally:
        release_probe.set()
        controller.shutdown()


def test_env_telegram_secrets_never_persist_to_config_json_on_unrelated_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-002: Env-sourced Telegram secrets must not leak into config.json on unrelated saves."""
    from face_lock.config import AppConfig, save_config

    cfg_path = tmp_path / "config.json"
    # Pre-seed config.json with distinct persisted values (or empty).
    save_config(
        AppConfig(telegram_token="", telegram_chat_id=""),
        cfg_path,
    )

    monkeypatch.setenv(ENV_TG_TOKEN, "987654321:ENV_SECRET_TOKEN_NEVER_SAVE")
    monkeypatch.setenv(ENV_TG_CHAT_ID, "555666777")

    controller = FaceLockController(
        config_path=cfg_path,
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=_FakeRecognizer(),  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=lambda _idx: _FakeCamera(),
        annotate_preview=False,
    )
    try:
        pub = controller.get_public_config()
        assert pub["tg_configured"] is True
        assert pub["tg_token_set"] is True
        assert pub["tg_token_from_env"] is True
        assert pub["tg_chat_id_from_env"] is True
        assert pub["tg_chat_id"] == "555666777"

        # Save unrelated settings (mode, language, tolerance, interval, max_snapshots).
        updated = controller.update_config(
            {
                "mode": "walk_away",
                "language": "de",
                "tolerance": 0.48,
                "interval": 0.35,
                "max_snapshots": 25,
            }
        )
        assert updated["tg_token_from_env"] is True
        assert updated["tg_chat_id_from_env"] is True
        assert updated["tg_configured"] is True

        # config.json on disk MUST NOT contain the env secrets!
        on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert on_disk["mode"] == "walk_away"
        assert on_disk["language"] == "de"
        assert on_disk["telegram_token"] == ""
        assert on_disk["telegram_chat_id"] == ""

        # Explicitly supplying tg_token persists ONLY the token and flips tg_token_from_env.
        after_tok = controller.update_config({"tg_token": "111222333:USER_EXPLICIT_TOKEN"})
        assert after_tok["tg_token_from_env"] is False
        assert after_tok["tg_chat_id_from_env"] is True
        on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert on_disk["telegram_token"] == "111222333:USER_EXPLICIT_TOKEN"
        assert on_disk["telegram_chat_id"] == ""

        # Explicitly supplying tg_chat_id persists chat_id and flips tg_chat_id_from_env.
        after_chat = controller.update_config({"tg_chat_id": "123123"})
        assert after_chat["tg_chat_id_from_env"] is False
        on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert on_disk["telegram_chat_id"] == "123123"

        # clear_tg_token clears persisted token as well.
        after_clear = controller.update_config({"clear_tg_token": True})
        assert after_clear["tg_token_set"] is False
        assert after_clear["tg_token_from_env"] is False
        on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert on_disk["telegram_token"] == ""
    finally:
        controller.shutdown()


def test_get_with_body_rejected_with_400_connection_close_and_handler_timeout(
    web_env: dict[str, Any],
) -> None:
    """QA-004: GET with Content-Length > 0 or Transfer-Encoding returns 400+close; timeout=15.0."""
    from face_lock.web.server import FaceLockRequestHandler

    assert FaceLockRequestHandler.timeout == 15.0

    port = web_env["port"]

    # 1. GET /api/status with Content-Length: 10 -> 400 + Connection: close.
    st, hdrs, body = _raw_request(
        port,
        "GET",
        "/api/status",
        headers={"Host": f"127.0.0.1:{port}", "Content-Length": "10"},
        body=b"0123456789",
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert "GET" in json.loads(body)["error"]

    # 2. GET /api/status with Transfer-Encoding: chunked -> 400 + Connection: close.
    st, hdrs, body = _raw_request(
        port,
        "GET",
        "/api/status",
        headers={"Host": f"127.0.0.1:{port}", "Transfer-Encoding": "chunked"},
        body=b"0\r\n\r\n",
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert "GET" in json.loads(body)["error"]

    # 3. Normal GET /api/status (and Content-Length: 0) still succeeds cleanly.
    st, _, _ = _raw_request(
        port,
        "GET",
        "/api/status",
        headers={"Host": f"127.0.0.1:{port}", "Content-Length": "0"},
    )
    assert st == 200


def test_post_settings_updates_running_engine_interval_and_max_snapshots(
    web_env: dict[str, Any],
) -> None:
    """QA-005: POST /api/settings live-updates interval & max_snapshots on armed MonitorEngine."""
    from face_lock.storage import save_encodings

    port = web_env["port"]
    controller: FaceLockController = web_env["controller"]
    recognizer: _FakeRecognizer = web_env["recognizer"]
    enc_path: Path = web_env["tmp_path"] / "encodings.npz"
    save_encodings([recognizer.owner_vec.copy()], path=enc_path)

    st, _, _ = _raw_request(
        port, "POST", "/api/arm", headers=_auth_headers(web_env), body=b"{}"
    )
    assert st == 200
    engine = controller._engine
    assert engine is not None
    assert engine.get_status().running is True

    st, _, body = _raw_request(
        port,
        "POST",
        "/api/settings",
        headers=_auth_headers(web_env),
        body=json.dumps({"interval": 0.42, "max_snapshots": 12}).encode(),
    )
    assert st == 200
    parsed = json.loads(body)
    assert parsed["interval"] == 0.42
    assert parsed["max_snapshots"] == 12

    # Same running engine instance updated in-place (no disarm/re-arm required).
    assert controller._engine is engine
    assert engine._config.interval == 0.42
    assert engine._snapshot_store.max_snapshots == 12


def test_server_bind_avoids_reverse_dns_getfqdn_stall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FaceLockHTTPServer.server_bind() skips socket.getfqdn() to avoid 35s macOS DNS stalls."""
    import socket

    def _forbid_getfqdn(_name: str = "") -> str:
        raise AssertionError("socket.getfqdn() must not be called during 127.0.0.1 bind")

    monkeypatch.setattr(socket, "getfqdn", _forbid_getfqdn)

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=_FakeRecognizer(),  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=lambda _idx: _FakeCamera(),
        annotate_preview=False,
    )
    server = create_web_server(controller, port=0)
    try:
        assert server.server_name == "127.0.0.1"
        assert server.server_port == server.bound_port
        assert server.bound_port > 0
    finally:
        server.server_close()
        controller.shutdown()


def test_graceful_half_close_and_drain_bounds_bytes_and_timeout(
    web_env: dict[str, Any],
) -> None:
    """Error close half-closes SHUT_WR and drains unread bytes within strict byte/time caps."""
    import socket

    from face_lock.web.server import (
        _CLOSE_DRAIN_DEADLINE_SECONDS,
        _CLOSE_DRAIN_MAX_BYTES,
        _CLOSE_DRAIN_POLL_TIMEOUT,
        FaceLockRequestHandler,
    )

    assert _CLOSE_DRAIN_POLL_TIMEOUT <= 0.05
    assert _CLOSE_DRAIN_DEADLINE_SECONDS <= 0.10
    assert _CLOSE_DRAIN_MAX_BYTES == 64 * 1024

    class _FakeConn:
        def __init__(self, chunks: list[bytes | Exception], initial_timeout: float = 15.0) -> None:
            self._chunks = list(chunks)
            self._timeout: float | None = initial_timeout
            self.shutdown_calls: list[int] = []
            self.timeouts_seen: list[float | None] = []
            self.bytes_read = 0

        def shutdown(self, how: int) -> None:
            self.shutdown_calls.append(how)

        def gettimeout(self) -> float | None:
            return self._timeout

        def settimeout(self, val: float | None) -> None:
            self._timeout = val
            self.timeouts_seen.append(val)

        def recv(self, bufsize: int) -> bytes:
            if not self._chunks:
                return b""
            nxt = self._chunks.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            data = nxt[:bufsize]
            self.bytes_read += len(data)
            return data

    # 1. Small unread body followed by EOF -> SHUT_WR + drained cleanly + timeout restored.
    handler = FaceLockRequestHandler.__new__(FaceLockRequestHandler)
    small_conn = _FakeConn([b"unexpected-body", b""])
    handler.connection = small_conn  # type: ignore[assignment]
    handler._graceful_half_close_and_drain()
    assert small_conn.shutdown_calls == [socket.SHUT_WR]
    assert small_conn.bytes_read == len(b"unexpected-body")
    assert small_conn.gettimeout() == 15.0

    # 2. Flood stream (> 64 KiB) stops strictly at _CLOSE_DRAIN_MAX_BYTES.
    flood_conn = _FakeConn([b"x" * 4096] * 40)
    handler.connection = flood_conn  # type: ignore[assignment]
    handler._graceful_half_close_and_drain()
    assert flood_conn.shutdown_calls == [socket.SHUT_WR]
    assert flood_conn.bytes_read == _CLOSE_DRAIN_MAX_BYTES
    assert flood_conn.gettimeout() == 15.0

    # 3. Stalled client hitting TimeoutError exits immediately without raising.
    stalled_conn = _FakeConn([TimeoutError("timed out")])
    handler.connection = stalled_conn  # type: ignore[assignment]
    handler._graceful_half_close_and_drain()
    assert stalled_conn.shutdown_calls == [socket.SHUT_WR]
    assert stalled_conn.gettimeout() == 15.0
    assert any(t is not None and t <= _CLOSE_DRAIN_POLL_TIMEOUT for t in stalled_conn.timeouts_seen)

    # 4. Real loopback DELETE with 32 KiB unread body still delivers clean 400 + Connection: close.
    port = web_env["port"]
    st, hdrs, body = _raw_request(
        port,
        "DELETE",
        "/api/snapshots/intruder_20261222_150000_123456.jpg",
        headers=_auth_headers(web_env, json_ct=False),
        body=b"A" * (32 * 1024),
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert "DELETE" in json.loads(body)["error"]


def _raw_wire_http(port: int, raw_request: bytes) -> tuple[int, dict[str, str], bytes]:
    """Send raw HTTP/1.1 bytes over loopback TCP without http.client header normalization."""
    import socket

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    raw_resp = b"".join(chunks)
    head, _, body = raw_resp.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    status_code = int(lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers, body


def test_rejects_duplicate_content_length_and_split_transfer_encoding(
    web_env: dict[str, Any],
) -> None:
    """QA-003: Reject duplicate/malformed Content-Length and blank/split Transfer-Encoding."""
    port = web_env["port"]
    host = f"127.0.0.1:{port}"
    origin = f"http://{host}"
    cookie = f"facelock_session={web_env['session']}"
    csrf = web_env["csrf"]

    def _post_raw(extra_headers: str, body: bytes = b"{}") -> bytes:
        return (
            f"POST /api/config HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            f"Origin: {origin}\r\n"
            f"Cookie: {cookie}\r\n"
            f"X-FaceLock-Token: {csrf}\r\n"
            f"Content-Type: application/json\r\n"
            f"{extra_headers}\r\n"
        ).encode("ascii") + body

    # 1. Duplicate Content-Length on POST
    st, hdrs, _ = _raw_wire_http(port, _post_raw("Content-Length: 2\r\nContent-Length: 2\r\n"))
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    # 2. Comma-separated Content-Length on POST
    st, hdrs, _ = _raw_wire_http(port, _post_raw("Content-Length: 2, 2\r\n"))
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    # 3. Non-ASCII-digit Content-Length (+2, 2_0) on POST
    for bad_cl in ("+2", "2_0", "-1", ""):
        st, hdrs, _ = _raw_wire_http(port, _post_raw(f"Content-Length: {bad_cl}\r\n"))
        assert st == 400
        assert hdrs.get("connection", "").lower() == "close"

    # 4. Split Transfer-Encoding with blank first value on POST
    st, hdrs, _ = _raw_wire_http(
        port,
        _post_raw("Transfer-Encoding: \r\nTransfer-Encoding: chunked\r\n", b"0\r\n\r\n"),
    )
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    # 5. Blank Transfer-Encoding on GET and DELETE
    get_te = (
        f"GET /api/status HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Transfer-Encoding: \r\n"
        f"Transfer-Encoding: chunked\r\n\r\n"
    ).encode("ascii")
    st, hdrs, _ = _raw_wire_http(port, get_te)
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    del_te = (
        f"DELETE /api/snapshots HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Origin: {origin}\r\n"
        f"Cookie: {cookie}\r\n"
        f"X-FaceLock-Token: {csrf}\r\n"
        f"Transfer-Encoding: \r\n\r\n"
    ).encode("ascii")
    st, hdrs, _ = _raw_wire_http(port, del_te)
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    # 6. Duplicate Content-Length on GET
    get_dup_cl = (
        f"GET /api/status HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Content-Length: 0\r\n"
        f"Content-Length: 0\r\n\r\n"
    ).encode("ascii")
    st, hdrs, _ = _raw_wire_http(port, get_dup_cl)
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"


def test_unsupported_http_methods_enforce_host_and_security_headers(
    web_env: dict[str, Any],
) -> None:
    """QA-007: Unsupported methods enforce Host guard, security headers, and Connection: close."""
    port = web_env["port"]
    valid_host = f"127.0.0.1:{port}"

    for method in ("OPTIONS", "HEAD", "PATCH", "TRACE"):
        # Valid Host -> 405 Method Not Allowed with full security headers + Connection: close.
        raw_ok = f"{method} /api/status HTTP/1.1\r\nHost: {valid_host}\r\n\r\n".encode("ascii")
        st, hdrs, body = _raw_wire_http(port, raw_ok)
        assert st == 405, f"Expected 405 for {method}, got {st}"
        assert hdrs.get("connection", "").lower() == "close"
        assert hdrs.get("allow") == "GET, POST, PUT, DELETE"
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("x-frame-options") == "DENY"
        assert hdrs.get("referrer-policy") == "no-referrer"
        assert hdrs.get("cross-origin-resource-policy") == "same-origin"
        assert "default-src 'self'" in hdrs.get("content-security-policy", "")
        assert hdrs.get("cache-control") == "private, no-store"
        if method == "HEAD":
            assert body == b""
        else:
            assert json.loads(body)["error"] == "Method not allowed."

        # Foreign Host -> 403 Forbidden with full security headers + Connection: close.
        raw_evil = f"{method} /api/status HTTP/1.1\r\nHost: evil.example\r\n\r\n".encode("ascii")
        st, hdrs, body = _raw_wire_http(port, raw_evil)
        assert st == 403, f"Expected 403 for {method} with invalid Host, got {st}"
        assert hdrs.get("connection", "").lower() == "close"
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("x-frame-options") == "DENY"
        assert "default-src 'self'" in hdrs.get("content-security-policy", "")
        if method == "HEAD":
            assert body == b""


def test_served_app_js_handles_camera_error_stop_and_preview_pause(
    web_env: dict[str, Any],
) -> None:
    """QA-001: Served app.js treats camera_error as stoppable and stops preview polling."""
    port = web_env["port"]
    st, _hdrs, body = _raw_request(port, "GET", "/static/app.js")
    assert st == 200
    js = body.decode("utf-8")
    assert 'st.armed || st.state === "camera_error"' in js
    assert 'currentStatus.armed || currentStatus.state === "camera_error"' in js
    assert 'currentStatus.camera_state === "error"' in js


def test_rejects_oversized_digit_content_length_with_400_and_close(
    web_env: dict[str, Any],
) -> None:
    """Reject >16-digit Content-Length (e.g. 5000 digits) with 400 + Connection: close."""
    port = web_env["port"]
    host = f"127.0.0.1:{port}"
    origin = f"http://{host}"
    cookie = f"facelock_session={web_env['session']}"
    csrf = web_env["csrf"]
    huge_cl = "9" * 5000

    # 1. POST /api/config with 5000-digit Content-Length -> 400 + Connection: close (not 500).
    post_req = (
        f"POST /api/config HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Origin: {origin}\r\n"
        f"Cookie: {cookie}\r\n"
        f"X-FaceLock-Token: {csrf}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {huge_cl}\r\n\r\n"
    ).encode("ascii")
    st, hdrs, body = _raw_wire_http(port, post_req)
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert json.loads(body)["error"] == "Invalid Content-Length header."

    # 2. GET /api/status with 5000-digit Content-Length -> 400 + Connection: close (no crash).
    get_req = (
        f"GET /api/status HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Content-Length: {huge_cl}\r\n\r\n"
    ).encode("ascii")
    st, hdrs, body = _raw_wire_http(port, get_req)
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"
    assert json.loads(body)["error"] == "Invalid Content-Length header."

    # 3. Boundary: 17-digit Content-Length -> 400 + Connection: close; 16-digit -> 413.
    post_17 = (
        f"POST /api/config HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Origin: {origin}\r\n"
        f"Cookie: {cookie}\r\n"
        f"X-FaceLock-Token: {csrf}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {'1' * 17}\r\n\r\n"
    ).encode("ascii")
    st, hdrs, _ = _raw_wire_http(port, post_17)
    assert st == 400
    assert hdrs.get("connection", "").lower() == "close"

    post_16 = (
        f"POST /api/config HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Origin: {origin}\r\n"
        f"Cookie: {cookie}\r\n"
        f"X-FaceLock-Token: {csrf}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {'1' * 16}\r\n\r\n"
    ).encode("ascii")
    st, hdrs, _ = _raw_wire_http(port, post_16)
    assert st == 413
    assert hdrs.get("connection", "").lower() == "close"


def test_win32_disables_reuse_address_and_sets_exclusive_addr_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows server bind disables SO_REUSEADDR and sets SO_EXCLUSIVEADDRUSE before bind()."""
    import socket
    import sys

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        locker=_FakeLocker(),
    )

    events: list[tuple[Any, ...]] = []

    class _SpySocket:
        def setsockopt(self, level: int, optname: int, value: int) -> None:
            events.append(("setsockopt", level, optname, value))

        def bind(self, addr: tuple[str, int]) -> None:
            events.append(("bind", addr))

        def getsockname(self) -> tuple[str, int]:
            return ("127.0.0.1", 54321)

        def listen(self, backlog: int) -> None:
            events.append(("listen", backlog))

        def close(self) -> None:
            events.append(("close",))

    def fake_socket(*_args: Any, **_kwargs: Any) -> _SpySocket:
        return _SpySocket()

    sentinel_exclusive = -98765
    try:
        # 1. Windows path: allow_reuse_address becomes False, SO_EXCLUSIVEADDRUSE set before bind().
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(socket, "SO_EXCLUSIVEADDRUSE", sentinel_exclusive, raising=False)
        monkeypatch.setattr(socket, "socket", fake_socket)

        win_server = FaceLockHTTPServer(("127.0.0.1", 8765), controller)
        try:
            assert win_server.allow_reuse_address is False
            assert win_server.bound_port == 54321
        finally:
            win_server.server_close()

        sockopt_calls = [e for e in events if e[0] == "setsockopt"]
        bind_idx = next(i for i, e in enumerate(events) if e[0] == "bind")
        excl_idx = events.index(("setsockopt", socket.SOL_SOCKET, sentinel_exclusive, 1))
        assert excl_idx < bind_idx
        assert all(call[2] != socket.SO_REUSEADDR for call in sockopt_calls)

        # 2. POSIX path: allow_reuse_address stays True for fast TIME_WAIT restarts.
        events.clear()
        monkeypatch.setattr(sys, "platform", "linux")
        posix_server = FaceLockHTTPServer(("127.0.0.1", 8765), controller)
        try:
            assert posix_server.allow_reuse_address is True
        finally:
            posix_server.server_close()

        sockopt_calls = [e for e in events if e[0] == "setsockopt"]
        assert ("setsockopt", socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) in sockopt_calls
        assert all(call[2] != sentinel_exclusive for call in sockopt_calls)
    finally:
        controller.shutdown()


def test_create_web_server_raises_oserror_on_occupied_loopback_port(
    tmp_path: Path,
) -> None:
    """Binding an already-occupied loopback port raises OSError instead of silent fallback."""
    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        locker=_FakeLocker(),
    )
    first = create_web_server(controller, port=0)
    try:
        occupied_port = first.bound_port
        with pytest.raises(OSError):
            create_web_server(controller, port=occupied_port)
    finally:
        first.server_close()
        controller.shutdown()


def test_exclusive_bind_blocks_so_reuseaddr_hijack_on_windows(
    tmp_path: Path,
) -> None:
    """A competing SO_REUSEADDR socket cannot hijack a live FaceLockHTTPServer port."""
    import errno
    import socket
    import sys

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        locker=_FakeLocker(),
    )
    first = FaceLockHTTPServer(("127.0.0.1", 0), controller)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as hijacker:
            hijacker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError) as exc_info:
                hijacker.bind(("127.0.0.1", first.bound_port))

        err = exc_info.value
        if sys.platform == "win32":
            winerr = getattr(err, "winerror", None)
            assert err.errno in (errno.EADDRINUSE, 10048, 10013) or winerr in (10048, 10013)
        else:
            assert err.errno == errno.EADDRINUSE
    finally:
        first.server_close()
        controller.shutdown()
