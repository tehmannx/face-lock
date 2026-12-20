"""Unit tests for strict single-face enrollment validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from face_lock.enrollment import (
    EnrollmentSession,
    EnrollmentStatus,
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
