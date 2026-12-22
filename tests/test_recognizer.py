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
    enhance_low_contrast_rgb,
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


def test_enhance_low_contrast_rgb_preserves_shape_dtype_and_boosts_contrast() -> None:
    # Low-contrast dark gradient simulating a backlit laptop webcam frame.
    grad = np.linspace(18, 42, 64, dtype=np.uint8)
    dark_rgb = np.broadcast_to(grad[:, None, None], (64, 64, 3)).copy()
    original_copy = dark_rgb.copy()

    enhanced = enhance_low_contrast_rgb(dark_rgb)

    assert enhanced.shape == dark_rgb.shape
    assert enhanced.dtype == np.uint8
    assert enhanced.flags["C_CONTIGUOUS"]
    # Input array must NEVER be mutated (keeps raw snapshots untouched).
    np.testing.assert_array_equal(dark_rgb, original_copy)
    # CLAHE expands dynamic range on low-contrast luminance gradients.
    assert float(enhanced.std()) > float(dark_rgb.std())


def test_analyze_frame_clahe_fallback_rescues_backlit_owner_and_encodes_unenhanced_rgb() -> None:
    owner_vec = np.zeros(128, dtype=np.float64)
    intruder_vec = np.ones(128, dtype=np.float64)
    known = np.zeros((1, 128), dtype=np.float64)

    # Low-contrast dark frame so enhanced_rgb differs measurably from raw rgb.
    grad = np.linspace(20, 40, 100, dtype=np.uint8)
    frame_bgr = np.broadcast_to(grad[:, None, None], (100, 100, 3)).copy()

    phone_box = (10, 40, 40, 10)
    owner_box = (55, 90, 90, 55)
    location_calls: list[float] = []
    encode_inputs_std: list[float] = []

    class _BacklitBackend:
        def face_locations(self, rgb, model="hog"):
            std = float(rgb.std())
            location_calls.append(std)
            if std <= 8.0:
                # Raw backlit frame: HOG only sees bright phone/unknown face.
                return [phone_box]
            # CLAHE-enhanced frame: HOG sees overlapping phone_box + rescued owner_box!
            return [(11, 39, 39, 11), owner_box]

        def face_encodings(self, rgb, locations):
            encode_inputs_std.append(float(rgb.std()))
            return [owner_vec if loc == owner_box else intruder_vec for loc in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    rec = FaceRecognizer(backend=_BacklitBackend(), detect_scale=1.0)
    result = rec.analyze_frame(frame_bgr, known, tolerance=0.55)

    assert result.owner_present is True
    assert result.unknown_present is True
    # Overlapping phone_box duplicate (IoU > 0.4) was merged away; exactly 2 faces remain.
    assert result.face_count == 2
    assert len(location_calls) == 2
    assert location_calls[1] > location_calls[0]
    # Both encoding calls MUST run on the original unenhanced rgb (low std), never CLAHE!
    assert len(encode_inputs_std) == 2
    assert all(std <= 8.0 for std in encode_inputs_std)


def test_analyze_frame_skips_clahe_when_owner_already_detected() -> None:
    owner_vec = np.zeros(128, dtype=np.float64)
    known = np.zeros((1, 128), dtype=np.float64)
    frame_bgr = np.full((64, 64, 3), 80, dtype=np.uint8)
    loc_calls = 0

    class _ClearBackend:
        def face_locations(self, rgb, model="hog"):
            nonlocal loc_calls
            loc_calls += 1
            return [(10, 40, 40, 10)]

        def face_encodings(self, rgb, locations):
            return [owner_vec for _ in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    rec = FaceRecognizer(backend=_ClearBackend(), detect_scale=1.0)
    res = rec.analyze_frame(frame_bgr, known, tolerance=0.55)
    assert res.owner_present is True
    assert loc_calls == 1  # Zero CLAHE overhead in good lighting!


def test_confirm_full_res_clahe_rescue_aborts_intruder_lock_but_not_shoulder_surf() -> None:
    owner_vec = np.zeros(128, dtype=np.float64)
    intruder_vec = np.ones(128, dtype=np.float64)
    known = np.zeros((1, 128), dtype=np.float64)

    grad = np.linspace(20, 40, 100, dtype=np.uint8)
    frame_bgr = np.broadcast_to(grad[:, None, None], (100, 100, 3)).copy()
    phone_box = (5, 35, 35, 5)
    owner_box = (55, 95, 95, 55)
    encode_stds: list[float] = []

    class _BacklitFullResBackend:
        def face_locations(self, rgb, model="hog"):
            if float(rgb.std()) <= 8.0:
                return [phone_box]
            return [phone_box, owner_box]

        def face_encodings(self, rgb, locations):
            encode_stds.append(float(rgb.std()))
            return [owner_vec if loc == owner_box else intruder_vec for loc in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    rec = FaceRecognizer(backend=_BacklitFullResBackend(), detect_scale=0.5)

    # INTRUDER_GUARD (require_no_owner=True): CLAHE rescues owner -> abort lock!
    still_unknown, owner_recognized = rec.confirm_full_res(
        frame_bgr, known, 0.55, require_no_owner=True
    )
    assert (still_unknown, owner_recognized) == (False, True)
    # Encodings were computed strictly from original unenhanced full_rgb.
    assert encode_stds and all(std <= 8.0 for std in encode_stds)

    # SHOULDER_SURF (require_no_owner=False): still confirms unknown and locks!
    still_unknown_surf, _ = rec.confirm_full_res(
        frame_bgr, known, 0.55, require_no_owner=False
    )
    assert still_unknown_surf is True


def test_dlib_calls_are_serialized_across_concurrent_threads() -> None:
    """P1: module-level _DLIB_LOCK serializes all dlib backend calls across threads & instances."""
    import threading
    import time

    probe_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    total_calls = 0
    owner_vec = np.zeros(128, dtype=np.float64)

    class _OverlapDetectorBackend:
        def _enter(self) -> None:
            nonlocal in_flight, max_in_flight, total_calls
            with probe_lock:
                in_flight += 1
                total_calls += 1
                max_in_flight = max(max_in_flight, in_flight)

        def _exit(self) -> None:
            nonlocal in_flight
            with probe_lock:
                in_flight -= 1

        def face_locations(self, rgb, model="hog"):
            self._enter()
            try:
                time.sleep(0.015)
                return [(10, 40, 40, 10)]
            finally:
                self._exit()

        def face_landmarks(self, rgb, face_locations=None, model="large"):
            self._enter()
            try:
                time.sleep(0.015)
                return [{"nose_tip": [(25, 25)], "chin": [(10, 30), (40, 30)]}]
            finally:
                self._exit()

        def face_encodings(self, rgb, locations):
            self._enter()
            try:
                time.sleep(0.015)
                return [owner_vec.copy() for _ in locations]
            finally:
                self._exit()

    backend = _OverlapDetectorBackend()
    rec_a = FaceRecognizer(backend=backend, detect_scale=1.0)
    rec_b = FaceRecognizer(backend=backend, detect_scale=1.0)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    barrier = threading.Barrier(6)
    errors: list[Exception] = []

    def worker(kind: int) -> None:
        try:
            barrier.wait(timeout=3.0)
            for _ in range(3):
                if kind % 3 == 0:
                    rec_a.detect_locations_rgb(rgb)
                elif kind % 3 == 1:
                    rec_b.detect_landmarks_rgb(rgb, face_locations=[(10, 40, 40, 10)])
                else:
                    rec_a.encode_faces_rgb(rgb, [(10, 40, 40, 10)])
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert errors == []
    assert total_calls == 18
    assert max_in_flight == 1


def test_confirm_full_res_clahe_catches_backlit_intruder_only_and_backlit_shoulder_surfer() -> None:
    """QA-001: CLAHE rescue in confirm_full_res() classifies both owner and unknown faces."""
    owner_vec = np.zeros(128, dtype=np.float64)
    intruder_vec = np.ones(128, dtype=np.float64)
    known = np.zeros((1, 128), dtype=np.float64)

    grad = np.linspace(20, 40, 100, dtype=np.uint8)
    frame_bgr = np.broadcast_to(grad[:, None, None], (100, 100, 3)).copy()
    owner_box = (5, 35, 35, 5)
    intruder_box = (55, 95, 95, 55)

    # Case 1: Backlit intruder ONLY (raw full-res sees 0 faces, CLAHE rescues intruder).
    intruder_encode_stds: list[float] = []

    class _BacklitIntruderOnlyBackend:
        def face_locations(self, rgb, model="hog"):
            if float(rgb.std()) <= 8.0:
                return []
            return [intruder_box]

        def face_encodings(self, rgb, locations):
            intruder_encode_stds.append(float(rgb.std()))
            return [intruder_vec for _ in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    rec_intruder = FaceRecognizer(backend=_BacklitIntruderOnlyBackend(), detect_scale=0.5)
    assert rec_intruder.confirm_full_res(
        frame_bgr, known, 0.55, require_no_owner=True
    ) == (True, False)
    assert intruder_encode_stds and all(std <= 8.0 for std in intruder_encode_stds)

    # Case 2: Lit owner + backlit shoulder-surfer (raw sees owner only, CLAHE rescues surfer).
    surf_encode_stds: list[float] = []

    class _BacklitShoulderSurferBackend:
        def face_locations(self, rgb, model="hog"):
            if float(rgb.std()) <= 8.0:
                return [owner_box]
            return [owner_box, intruder_box]

        def face_encodings(self, rgb, locations):
            surf_encode_stds.append(float(rgb.std()))
            return [owner_vec if loc == owner_box else intruder_vec for loc in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    rec_surf = FaceRecognizer(backend=_BacklitShoulderSurferBackend(), detect_scale=0.5)
    assert rec_surf.confirm_full_res(
        frame_bgr, known, 0.55, require_no_owner=False
    ) == (True, True)
    # In intruder_guard (require_no_owner=True), owner is still recognized -> no lock.
    assert rec_surf.confirm_full_res(
        frame_bgr, known, 0.55, require_no_owner=True
    ) == (False, True)
    assert surf_encode_stds and all(std <= 8.0 for std in surf_encode_stds)


def test_confirm_full_res_skips_redundant_clahe_on_owner_only_intruder_guard_frame() -> None:
    """PR #5 P2: confirmed owner-only frame in intruder_guard skips redundant full-res CLAHE."""
    owner_vec = np.zeros(128, dtype=np.float64)
    intruder_vec = np.ones(128, dtype=np.float64)
    known = np.zeros((1, 128), dtype=np.float64)
    grad = np.linspace(20, 40, 100, dtype=np.uint8)
    frame_bgr = np.broadcast_to(grad[:, None, None], (100, 100, 3)).copy()

    owner_loc_calls = 0

    class _OwnerOnlyBackend:
        def face_locations(self, rgb, model="hog"):
            nonlocal owner_loc_calls
            owner_loc_calls += 1
            return [(10, 40, 40, 10)]

        def face_encodings(self, rgb, locations):
            return [owner_vec for _ in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    rec_owner = FaceRecognizer(backend=_OwnerOnlyBackend(), detect_scale=0.5)
    # intruder_guard (require_no_owner=True): owner already confirmed -> skip CLAHE (1 call only).
    assert rec_owner.confirm_full_res(frame_bgr, known, 0.55, require_no_owner=True) == (
        False,
        True,
    )
    assert owner_loc_calls == 1

    # shoulder_surf (require_no_owner=False): no unknown yet -> still runs CLAHE pass (2 calls).
    owner_loc_calls = 0
    assert rec_owner.confirm_full_res(frame_bgr, known, 0.55, require_no_owner=False) == (
        False,
        True,
    )
    assert owner_loc_calls == 2

    # shoulder_surf (require_no_owner=False): unknown already confirmed -> skip CLAHE (1 call).
    unknown_loc_calls = 0

    class _UnknownAlreadyFoundBackend:
        def face_locations(self, rgb, model="hog"):
            nonlocal unknown_loc_calls
            unknown_loc_calls += 1
            return [(10, 40, 40, 10)]

        def face_encodings(self, rgb, locations):
            return [intruder_vec for _ in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    rec_unknown = FaceRecognizer(backend=_UnknownAlreadyFoundBackend(), detect_scale=0.5)
    assert rec_unknown.confirm_full_res(frame_bgr, known, 0.55, require_no_owner=False) == (
        True,
        False,
    )
    assert unknown_loc_calls == 1
