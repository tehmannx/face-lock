"""Unit tests for face_recognition_models import guard and full-res confirmation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from face_lock import recognizer as recognizer_mod
from face_lock.recognizer import (
    DETECT_SCALE,
    FaceEngineImportError,
    FaceRecognizer,
    load_face_recognition_module,
)


def test_import_guard_checks_face_recognition_models_before_face_recognition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import_order: list[str] = []

    def fake_import(name: str):
        import_order.append(name)
        if name == "face_recognition_models":
            raise ModuleNotFoundError("No module named 'pkg_resources'")
        return SimpleNamespace(name=name)

    monkeypatch.setattr(recognizer_mod.importlib, "import_module", fake_import)

    with pytest.raises(FaceEngineImportError, match="setuptools<81"):
        load_face_recognition_module()

    # Must abort before ever attempting to import face_recognition (which would exit 0!).
    assert import_order == ["face_recognition_models"]


def test_import_guard_reports_missing_dlib_and_face_recognition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_dlib(name: str):
        if name == "dlib":
            raise ModuleNotFoundError("No module named 'dlib'")
        return SimpleNamespace(name=name)

    monkeypatch.setattr(recognizer_mod.importlib, "import_module", fail_dlib)
    with pytest.raises(FaceEngineImportError, match="dlib-bin"):
        load_face_recognition_module()

    def fail_fr(name: str):
        if name == "face_recognition":
            raise ModuleNotFoundError("No module named 'face_recognition'")
        return SimpleNamespace(name=name)

    monkeypatch.setattr(recognizer_mod.importlib, "import_module", fail_fr)
    with pytest.raises(FaceEngineImportError, match="--no-deps"):
        load_face_recognition_module()


def test_analyze_frame_scales_boxes_back_and_classifies_faces() -> None:
    owner_vec = np.zeros(128, dtype=np.float64)
    intruder_vec = np.ones(128, dtype=np.float64)

    class _MockBackend:
        def face_locations(self, rgb, model="hog"):
            assert model == "hog"
            return [(10, 40, 50, 20), (15, 70, 55, 50)]

        def face_encodings(self, rgb, locations):
            return [owner_vec, intruder_vec]

        def face_distance(self, known, enc):
            return np.linalg.norm(known - enc, axis=1)

        def compare_faces(self, known, enc, tolerance=0.6):
            return list(np.linalg.norm(known - enc, axis=1) <= tolerance)

    recognizer = FaceRecognizer(backend=_MockBackend(), detect_scale=DETECT_SCALE)
    assert recognizer.detect_scale == 0.5

    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    known = np.zeros((1, 128), dtype=np.float64)

    result = recognizer.analyze_frame(frame, known, tolerance=0.55)
    assert result.face_count == 2
    assert result.owner_present is True
    assert result.unknown_present is True
    # Bounding boxes scaled back up by 1 / 0.5 = 2x.
    assert result.detections[0].location == (20, 80, 100, 40)
    assert result.detections[0].is_known is True
    assert result.detections[1].location == (30, 140, 110, 100)
    assert result.detections[1].is_known is False


def test_still_unknown_at_full_res_handles_intruder_owner_phantom_and_shoulder_surf() -> None:
    owner_vec = np.zeros(128, dtype=np.float64)
    intruder_vec = np.ones(128, dtype=np.float64)
    known = np.zeros((1, 128), dtype=np.float64)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    def make_backend(locs, encs):
        return SimpleNamespace(
            face_locations=lambda rgb, model="hog": locs,
            face_encodings=lambda rgb, locations: encs,
            face_distance=lambda k, e: np.linalg.norm(k - e, axis=1),
        )

    # Phantom (0 faces at full res) -> cancelled, owner_recognized=False.
    r_phantom = FaceRecognizer(backend=make_backend([], []))
    assert r_phantom.confirm_full_res(frame, known, 0.55, require_no_owner=True) == (False, False)

    # Owner recognized at full res -> cancelled for intruder mode, owner_recognized=True.
    r_owner = FaceRecognizer(backend=make_backend([(0, 10, 10, 0)], [owner_vec]))
    assert r_owner.confirm_full_res(frame, known, 0.55, require_no_owner=True) == (False, True)
    assert r_owner.still_unknown_at_full_res(frame, known, 0.55, require_no_owner=True) is False

    # Unknown face only -> confirmed!
    r_unknown = FaceRecognizer(backend=make_backend([(0, 10, 10, 0)], [intruder_vec]))
    assert r_unknown.confirm_full_res(frame, known, 0.55, require_no_owner=True) == (True, False)

    # Owner + unknown together:
    # - intruder mode (require_no_owner=True) -> False (owner present)
    # - shoulder_surf mode (require_no_owner=False) -> True (unknown confirmed!)
    r_both = FaceRecognizer(
        backend=make_backend([(0, 10, 10, 0), (10, 20, 20, 10)], [owner_vec, intruder_vec])
    )
    assert r_both.still_unknown_at_full_res(frame, known, 0.55, require_no_owner=True) is False
    assert r_both.still_unknown_at_full_res(frame, known, 0.55, require_no_owner=False) is True


@pytest.mark.parametrize(
    "bad_scale",
    [float("nan"), float("inf"), float("-inf"), 0.0, -0.5, 1.5, True],
)
def test_recognizer_rejects_invalid_detect_scale(bad_scale: object) -> None:
    """QA-006: detect_scale must reject NaN, inf, bool, <=0, and >1."""
    with pytest.raises(ValueError, match="detect_scale"):
        FaceRecognizer(detect_scale=bad_scale)  # type: ignore[arg-type]


def test_analyze_frame_and_confirm_full_res_use_consistent_strict_lt_tolerance() -> None:
    """Carryover #2: min_dist < tolerance consistently without calling compare_faces."""
    boundary_vec = np.zeros(128, dtype=np.float64)
    boundary_vec[0] = 0.55  # Distance to origin is exactly 0.55 == tolerance.
    known = np.zeros((1, 128), dtype=np.float64)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    class _DistanceOnlyBackend:
        def face_locations(self, rgb, model="hog"):
            return [(0, 10, 10, 0)]

        def face_encodings(self, rgb, locations):
            return [boundary_vec]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

        def compare_faces(self, *args, **kwargs):
            raise AssertionError("analyze_frame must derive is_known from face_distance directly")

    rec = FaceRecognizer(backend=_DistanceOnlyBackend(), detect_scale=1.0)
    analysis = rec.analyze_frame(frame, known, tolerance=0.55)
    assert analysis.owner_present is False
    assert analysis.unknown_present is True
    assert rec.confirm_full_res(frame, known, tolerance=0.55) == (True, False)


def test_detect_landmarks_rgb_uses_large_model_and_falls_back_to_small() -> None:
    calls: list[str] = []

    class _FallbackBackend:
        def face_landmarks(self, rgb, face_locations=None, model="large"):
            calls.append(model)
            if model == "large":
                raise RuntimeError("68-point model missing")
            return [{"nose_tip": [(100, 120)], "left_eye": [(80, 90)], "right_eye": [(120, 90)]}]

    rec = FaceRecognizer(backend=_FallbackBackend(), detect_scale=1.0)
    rgb = np.zeros((200, 200, 3), dtype=np.uint8)

    # Empty locations list short-circuits without calling backend.
    assert rec.detect_landmarks_rgb(rgb, face_locations=[]) == []
    assert calls == []

    # Large model fails -> automatically falls back to small model.
    lms = rec.detect_landmarks_rgb(rgb, face_locations=[(40, 150, 160, 50)], model="large")
    assert calls == ["large", "small"]
    assert len(lms) == 1
    assert lms[0]["nose_tip"] == [(100, 120)]
