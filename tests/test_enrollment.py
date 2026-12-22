"""Unit tests for strict single-face enrollment validation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from face_lock import enrollment as enrollment_mod
from face_lock.enrollment import (
    EnrollmentSession,
    EnrollmentStatus,
    classify_pose,
    estimate_head_yaw,
    run_cli_enrollment,
    validate_enrollment_frame,
)
from face_lock.storage import load_encodings


class _StubDetector:
    def __init__(self, locations: list[tuple[int, int, int, int]], encodings: list[np.ndarray]):
        self._locations = locations
        self._encodings = encodings
        self.encode_called = False

    def detect_locations_rgb(self, rgb_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        return list(self._locations)

    def encode_faces_rgb(self, rgb_frame: np.ndarray, locations) -> list[np.ndarray]:
        self.encode_called = True
        return list(self._encodings)


def _dummy_frame() -> np.ndarray:
    return np.zeros((100, 100, 3), dtype=np.uint8)


def test_zero_faces_rejected() -> None:
    detector = _StubDetector(locations=[], encodings=[])
    result = validate_enrollment_frame(_dummy_frame(), detector=detector)

    assert result.status == EnrollmentStatus.NO_FACE
    assert result.accepted is False
    assert result.face_count == 0
    assert result.encoding is None
    assert detector.encode_called is False


def test_multiple_faces_rejected_bystanders() -> None:
    detector = _StubDetector(
        locations=[(10, 40, 40, 10), (50, 80, 80, 50)],
        encodings=[np.ones(128), np.ones(128)],
    )
    result = validate_enrollment_frame(_dummy_frame(), detector=detector)

    assert result.status == EnrollmentStatus.MULTIPLE_FACES
    assert result.accepted is False
    assert result.face_count == 2
    assert len(result.locations) == 2
    assert result.encoding is None
    assert detector.encode_called is False


def test_single_face_accepted_with_128d_encoding() -> None:
    expected = np.linspace(-1.0, 1.0, 128, dtype=np.float64)
    detector = _StubDetector(locations=[(10, 60, 60, 10)], encodings=[expected])
    result = validate_enrollment_frame(_dummy_frame(), detector=detector)

    assert result.status == EnrollmentStatus.OK
    assert result.accepted is True
    assert result.face_count == 1
    assert result.encoding is not None
    assert result.encoding.shape == (128,)
    assert result.encoding.dtype == np.float64
    np.testing.assert_allclose(result.encoding, expected)


def test_single_face_with_invalid_or_empty_encoding_rejected() -> None:
    empty_enc = _StubDetector(locations=[(10, 60, 60, 10)], encodings=[])
    res1 = validate_enrollment_frame(_dummy_frame(), detector=empty_enc)
    assert res1.status == EnrollmentStatus.ENCODING_FAILED
    assert res1.accepted is False

    nan_vec = np.full(128, np.nan)
    nan_enc = _StubDetector(locations=[(10, 60, 60, 10)], encodings=[nan_vec])
    res2 = validate_enrollment_frame(_dummy_frame(), detector=nan_enc)
    assert res2.status == EnrollmentStatus.ENCODING_FAILED
    assert res2.accepted is False


def test_enrollment_session_saves_only_valid_single_face_frames(tmp_path: Path) -> None:
    vec = np.full(128, 0.25, dtype=np.float64)
    good_detector = _StubDetector(locations=[(5, 50, 50, 5)], encodings=[vec])
    session = EnrollmentSession(detector=good_detector)

    assert session.capture_frame(_dummy_frame()).accepted is True
    assert session.capture_frame(_dummy_frame()).accepted is True
    assert session.count == 2

    out = tmp_path / "encodings.npz"
    session.save(path=out)
    loaded = load_encodings(out, legacy_path=None)
    assert loaded.shape == (2, 128)


def test_run_cli_enrollment_bails_on_consecutive_camera_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    sleep_calls: list[float] = []
    wait_calls = 0

    class _FailingCap:
        released = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            return False, None

        def release(self) -> None:
            self.released = True

    cap = _FailingCap()

    def fake_wait_key(ms: int) -> int:
        nonlocal wait_calls
        wait_calls += 1
        return -1

    fake_cv2 = SimpleNamespace(
        WINDOW_AUTOSIZE=1,
        VideoCapture=lambda idx: cap,
        namedWindow=lambda name, flags: None,
        waitKey=fake_wait_key,
        destroyAllWindows=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(enrollment_mod.time, "sleep", lambda s: sleep_calls.append(s))

    with pytest.raises(RuntimeError, match="Camera read failed 3 consecutive times"):
        run_cli_enrollment(
            encodings_path=tmp_path / "encodings.npz",
            detector=_StubDetector([], []),
            max_consecutive_read_failures=3,
        )

    assert cap.released is True
    assert wait_calls == 3
    assert len(sleep_calls) == 2


def test_run_cli_enrollment_uses_open_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    open_calls: list[int] = []

    class _ImmediateQuitCap:
        released = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            return False, None

        def release(self) -> None:
            self.released = True

    cap = _ImmediateQuitCap()

    def fake_open_camera(index: int) -> _ImmediateQuitCap:
        open_calls.append(index)
        return cap

    def forbidden_video_capture(_index: int):
        raise AssertionError("run_cli_enrollment must use open_camera(), not cv2.VideoCapture()")

    fake_cv2 = SimpleNamespace(
        WINDOW_AUTOSIZE=1,
        VideoCapture=forbidden_video_capture,
        namedWindow=lambda name, flags: None,
        waitKey=lambda _ms: ord("q"),
        destroyAllWindows=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(enrollment_mod, "open_camera", fake_open_camera)

    with pytest.raises(RuntimeError, match="enrollment cancelled"):
        run_cli_enrollment(
            encodings_path=tmp_path / "encodings.npz",
            camera_index=2,
            detector=_StubDetector([], []),
        )

    assert open_calls == [2]
    assert cap.released is True


def _make_68pt_landmarks(
    *, chin_left: int = 100, chin_right: int = 300, nose_x: int = 200
) -> dict[str, list[tuple[int, int]]]:
    chin_mid = (chin_left + chin_right) // 2
    return {
        "chin": [(chin_left, 180), (chin_mid, 260), (chin_right, 180)],
        "nose_tip": [(nose_x - 2, 175), (nose_x, 178), (nose_x + 2, 175)],
    }


def _flip_landmarks_x(
    landmarks: dict[str, list[tuple[int, int]]], width: int
) -> dict[str, list[tuple[int, int]]]:
    return {
        key: [(width - 1 - x, y) for x, y in pts]
        for key, pts in landmarks.items()
    }


def test_estimate_head_yaw_68pt_mirror_sign_and_flip_invariance() -> None:
    width = 640

    # Straight ahead: nose_x == face_mid_x == 200 -> yaw == 0.0.
    frontal_raw = _make_68pt_landmarks(chin_left=100, chin_right=300, nose_x=200)
    assert estimate_head_yaw(frontal_raw, mirrored=False) == pytest.approx(0.0)
    assert estimate_head_yaw(_flip_landmarks_x(frontal_raw, width), mirrored=True) == pytest.approx(
        0.0
    )

    # User turns head to THEIR LEFT (looking toward left edge of laptop screen):
    # In raw unflipped webcam frame, nose shifts toward larger x (right side of raw image).
    # Mirror-space yaw MUST be negative (< 0).
    left_turn_raw = _make_68pt_landmarks(chin_left=100, chin_right=300, nose_x=220)
    yaw_left_raw = estimate_head_yaw(left_turn_raw, mirrored=False)
    yaw_left_mirrored = estimate_head_yaw(_flip_landmarks_x(left_turn_raw, width), mirrored=True)
    assert yaw_left_raw == pytest.approx(-0.20)
    assert yaw_left_mirrored == pytest.approx(-0.20)

    # User turns head to THEIR RIGHT (looking toward right edge of laptop screen):
    # In raw unflipped webcam frame, nose shifts toward smaller x (left side of raw image).
    # Mirror-space yaw MUST be positive (> 0).
    right_turn_raw = _make_68pt_landmarks(chin_left=100, chin_right=300, nose_x=180)
    yaw_right_raw = estimate_head_yaw(right_turn_raw, mirrored=False)
    yaw_right_mirrored = estimate_head_yaw(_flip_landmarks_x(right_turn_raw, width), mirrored=True)
    assert yaw_right_raw == pytest.approx(0.20)
    assert yaw_right_mirrored == pytest.approx(0.20)

    # Extreme offsets clamp strictly to [-1.0, 1.0].
    extreme_left = _make_68pt_landmarks(chin_left=100, chin_right=300, nose_x=450)
    extreme_right = _make_68pt_landmarks(chin_left=100, chin_right=300, nose_x=-50)
    assert estimate_head_yaw(extreme_left, mirrored=False) == -1.0
    assert estimate_head_yaw(extreme_right, mirrored=False) == 1.0


def test_estimate_head_yaw_5pt_small_model_fallback() -> None:
    # 5-point landmarks have nose_tip, left_eye, right_eye (no chin).
    # eye_mid_x = (150 + 250) / 2 = 200, eye_span = 100.
    frontal = {
        "left_eye": [(145, 120), (155, 120)],
        "right_eye": [(245, 120), (255, 120)],
        "nose_tip": [(200, 165)],
    }
    assert estimate_head_yaw(frontal, mirrored=False) == pytest.approx(0.0)

    # User turns LEFT -> raw nose shifts to larger x (215) -> mirror yaw == -0.15.
    left_raw = {**frontal, "nose_tip": [(215, 165)]}
    assert estimate_head_yaw(left_raw, mirrored=False) == pytest.approx(-0.15)
    assert estimate_head_yaw(_flip_landmarks_x(left_raw, 640), mirrored=True) == pytest.approx(
        -0.15
    )

    # User turns RIGHT -> raw nose shifts to smaller x (185) -> mirror yaw == +0.15.
    right_raw = {**frontal, "nose_tip": [(185, 165)]}
    assert estimate_head_yaw(right_raw, mirrored=False) == pytest.approx(0.15)
    assert estimate_head_yaw(_flip_landmarks_x(right_raw, 640), mirrored=True) == pytest.approx(
        0.15
    )


def test_estimate_head_yaw_returns_none_for_missing_or_degenerate_landmarks() -> None:
    assert estimate_head_yaw({}) is None
    assert estimate_head_yaw({"chin": [(100, 100), (200, 100)]}) is None
    assert estimate_head_yaw({"nose_tip": [(150, 150)]}) is None
    assert estimate_head_yaw({"chin": [(150, 100), (150, 200)], "nose_tip": [(150, 150)]}) is None


def test_classify_pose_uncalibrated_and_calibrated_baseline() -> None:
    # Uncalibrated (before center baseline is recorded): uses center_tolerance=0.16.
    assert classify_pose(0.0) == "center"
    assert classify_pose(0.16) == "center"
    assert classify_pose(-0.16) == "center"
    assert classify_pose(-0.17) == "left"
    assert classify_pose(0.17) == "right"

    # Calibrated with baseline_yaw=0.0: uses turn_threshold=0.10.
    assert classify_pose(0.0, baseline_yaw=0.0) == "center"
    assert classify_pose(-0.09, baseline_yaw=0.0) == "center"
    assert classify_pose(0.09, baseline_yaw=0.0) == "center"
    assert classify_pose(-0.10, baseline_yaw=0.0) == "left"
    assert classify_pose(0.10, baseline_yaw=0.0) == "right"

    # Calibrated with off-center camera baseline (+0.06):
    # turning left to -0.04 gives delta = -0.10 -> "left";
    # staying at +0.06 gives delta = 0.0 -> "center";
    # turning right to +0.16 gives delta = +0.10 -> "right".
    assert classify_pose(0.06, baseline_yaw=0.06) == "center"
    assert classify_pose(-0.03, baseline_yaw=0.06) == "center"
    assert classify_pose(-0.04, baseline_yaw=0.06) == "left"
    assert classify_pose(0.15, baseline_yaw=0.06) == "center"
    assert classify_pose(0.16, baseline_yaw=0.06) == "right"

    with pytest.raises(ValueError, match="yaw"):
        classify_pose(float("nan"))
    with pytest.raises(ValueError, match="baseline_yaw"):
        classify_pose(0.0, baseline_yaw=float("inf"))
