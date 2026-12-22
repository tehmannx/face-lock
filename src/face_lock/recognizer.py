"""dlib / face_recognition wrapper with explicit model checks and full-res confirmation."""

from __future__ import annotations

import importlib
import math
import sys
import threading
import types
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from face_lock.runtime import is_frozen, resolve_bundled_resource

# Serialize all dlib / face_recognition model calls across threads because dlib's
# global HOG detector, 68-point/5-point shape predictors, and ResNet face encoder
# are not thread-safe when invoked concurrently from preview, enrollment, and monitor threads.
_DLIB_LOCK = threading.RLock()

# Resize factor before HOG face detection — 4x faster than full res.
# Do not lower: at 0.33 a partially occluded face (e.g. hand over mouth) yields
# a partial detection box, and encoding that strip scores the owner as unknown
# (measured 0.72 vs 0.37 at full res).
DETECT_SCALE: float = 0.5

FaceBox = tuple[int, int, int, int]
LandmarkMap = dict[str, list[tuple[int, int]]]


class FaceEngineImportError(RuntimeError):
    """Raised when dlib / face_recognition_models / face_recognition cannot be imported."""


_FACE_MODEL_LOCATORS: tuple[tuple[str, str], ...] = (
    ("pose_predictor_model_location", "shape_predictor_68_face_landmarks.dat"),
    ("pose_predictor_five_point_model_location", "shape_predictor_5_face_landmarks.dat"),
    ("face_recognition_model_location", "dlib_face_recognition_resnet_model_v1.dat"),
    ("cnn_face_detector_model_location", "mmod_human_face_detector.dat"),
)


def _resolve_frozen_model_paths() -> dict[str, Path] | None:
    """Resolve all 4 ``face_recognition_models`` ``.dat`` files inside ``_MEIPASS``."""
    resolved: dict[str, Path] = {}
    for attr_name, filename in _FACE_MODEL_LOCATORS:
        candidate = resolve_bundled_resource("face_recognition_models", "models", filename)
        if candidate is None or not candidate.is_file():
            return None
        resolved[attr_name] = candidate
    return resolved


def _make_static_locator(path_str: str) -> Any:
    def _locate() -> str:
        return path_str

    return _locate


def _ensure_frozen_face_models(models_mod: Any) -> None:
    """Ensure ``face_recognition_models`` locators point to existing ``.dat`` files when frozen."""
    if not is_frozen():
        return

    for attr_name, filename in _FACE_MODEL_LOCATORS:
        locator = getattr(models_mod, attr_name, None)
        valid_existing = False
        if callable(locator):
            try:
                candidate_path = Path(locator())
                valid_existing = candidate_path.is_file()
            except Exception:
                valid_existing = False
        if valid_existing:
            continue

        bundled = resolve_bundled_resource("face_recognition_models", "models", filename)
        if bundled is not None and bundled.is_file():
            setattr(models_mod, attr_name, _make_static_locator(str(bundled)))
        else:
            raise FaceEngineImportError(
                f"Bundled face recognition model file {filename!r} is missing from the "
                "application bundle."
            )


def load_face_recognition_module() -> Any:
    """Import ``face_recognition`` safely, checking ``face_recognition_models`` first.

    ``face_recognition`` catches missing ``face_recognition_models`` at import time
    and calls ``quit()`` (exiting with status code 0!). Checking
    ``face_recognition_models`` and ``dlib`` explicitly before importing
    ``face_recognition`` guarantees missing models or ``pkg_resources`` fail loudly.
    """
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"pkg_resources is deprecated.*",
                category=UserWarning,
            )
            models_mod = importlib.import_module("face_recognition_models")
    except Exception as exc:
        bundled_models = _resolve_frozen_model_paths() if is_frozen() else None
        if bundled_models is not None:
            shim = types.ModuleType("face_recognition_models")
            for attr_name, model_path in bundled_models.items():
                setattr(shim, attr_name, _make_static_locator(str(model_path)))
            sys.modules["face_recognition_models"] = shim
            models_mod = shim
        else:
            raise FaceEngineImportError(
                "Failed to import `face_recognition_models` (required by `face_recognition`). "
                "Ensure `face-recognition-models` and `setuptools<81` (for `pkg_resources`) "
                f"are installed. Original error: {type(exc).__name__}: {exc}"
            ) from exc

    _ensure_frozen_face_models(models_mod)

    try:
        importlib.import_module("dlib")
    except Exception as exc:
        raise FaceEngineImportError(
            "Failed to import `dlib`. Install pre-compiled binary wheels with "
            f"`pip install dlib-bin`. Original error: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        return importlib.import_module("face_recognition")
    except Exception as exc:
        raise FaceEngineImportError(
            "Failed to import `face_recognition`. Install it without pulling the source-only "
            "`dlib` sdist via `pip install --no-deps face_recognition`. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc


@dataclass(frozen=True)
class FaceDetection:
    """Single detected face in original (unscaled) frame coordinates."""

    location: FaceBox  # (top, right, bottom, left)
    is_known: bool
    min_distance: float


@dataclass(frozen=True)
class AnalysisResult:
    """Recognition summary for one camera frame."""

    detections: tuple[FaceDetection, ...]
    owner_present: bool
    unknown_present: bool
    face_count: int


def _bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(frame_bgr[:, :, 2::-1])


def enhance_low_contrast_rgb(rgb_frame: np.ndarray) -> np.ndarray:
    """Apply LAB-space CLAHE to luminance to rescue backlit or low-contrast faces.

    Does not mutate ``rgb_frame`` and returns a contiguous ``uint8`` RGB array
    with the same shape so raw snapshots and original encoding pixels stay intact.
    """
    import cv2

    rgb_u8 = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return np.ascontiguousarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


def _box_iou(box_a: FaceBox, box_b: FaceBox) -> float:
    """Compute Intersection-over-Union for ``(top, right, bottom, left)`` boxes."""
    top_a, right_a, bottom_a, left_a = box_a
    top_b, right_b, bottom_b, left_b = box_b
    inter_top = max(top_a, top_b)
    inter_left = max(left_a, left_b)
    inter_bottom = min(bottom_a, bottom_b)
    inter_right = min(right_a, right_b)
    inter_h = max(0, inter_bottom - inter_top)
    inter_w = max(0, inter_right - inter_left)
    inter_area = inter_h * inter_w
    if inter_area <= 0:
        return 0.0
    area_a = max(0, bottom_a - top_a) * max(0, right_a - left_a)
    area_b = max(0, bottom_b - top_b) * max(0, right_b - left_b)
    union = area_a + area_b - inter_area
    return 0.0 if union <= 0 else float(inter_area) / float(union)


def _merge_non_overlapping_boxes(
    existing: Sequence[FaceBox],
    candidates: Sequence[FaceBox],
    *,
    iou_threshold: float = 0.4,
) -> list[FaceBox]:
    """Return candidate boxes whose IoU with all existing/accepted boxes is ``< iou_threshold``."""
    accepted: list[FaceBox] = []
    seen = list(existing)
    for cand in candidates:
        if all(_box_iou(cand, box) < iou_threshold for box in seen):
            accepted.append(cand)
            seen.append(cand)
    return accepted


def _resize_frame(frame_bgr: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame_bgr
    import cv2

    return cv2.resize(frame_bgr, (0, 0), fx=scale, fy=scale)


class FaceRecognizer:
    """Wraps ``face_recognition`` (dlib HOG + 128-d ResNet embeddings)."""

    def __init__(
        self,
        *,
        backend: Any = None,
        detect_scale: float = DETECT_SCALE,
        model: str = "hog",
    ) -> None:
        if (
            isinstance(detect_scale, bool)
            or not isinstance(detect_scale, (int, float))
            or not math.isfinite(detect_scale)
            or detect_scale <= 0
            or detect_scale > 1.0
        ):
            raise ValueError(
                f"detect_scale must be a finite number in (0, 1.0], got {detect_scale!r}"
            )
        self._backend = backend
        self._detect_scale = detect_scale
        self._model = model

    @property
    def detect_scale(self) -> float:
        return self._detect_scale

    def ensure_ready(self) -> Any:
        """Load and cache the ``face_recognition`` backend module."""
        with _DLIB_LOCK:
            if self._backend is None:
                self._backend = load_face_recognition_module()
            return self._backend

    def detect_locations_rgb(
        self,
        rgb_frame: np.ndarray,
        *,
        upsample: int = 1,
    ) -> list[FaceBox]:
        """Detect face bounding boxes ``(top, right, bottom, left)`` on an RGB frame."""
        with _DLIB_LOCK:
            backend = self.ensure_ready()
            if upsample == 1:
                raw = backend.face_locations(rgb_frame, model=self._model)
            else:
                try:
                    raw = backend.face_locations(
                        rgb_frame,
                        number_of_times_to_upsample=upsample,
                        model=self._model,
                    )
                except TypeError:
                    raw = backend.face_locations(rgb_frame, model=self._model)
        return [(int(t), int(r), int(b), int(left)) for t, r, b, left in raw]

    def detect_landmarks_rgb(
        self,
        rgb_frame: np.ndarray,
        face_locations: Sequence[FaceBox] | None = None,
        model: str = "large",
    ) -> list[LandmarkMap]:
        """Detect facial landmarks on an RGB frame, falling back to ``model='small'``."""
        if face_locations is not None and len(face_locations) == 0:
            return []

        locs_arg = list(face_locations) if face_locations is not None else None

        raw: Any = None
        primary_failed = False
        with _DLIB_LOCK:
            backend = self.ensure_ready()
            try:
                raw = backend.face_landmarks(rgb_frame, face_locations=locs_arg, model=model)
            except Exception:
                if model == "small":
                    raise
                primary_failed = True

            if model != "small" and (primary_failed or (locs_arg and not raw)):
                try:
                    raw = backend.face_landmarks(rgb_frame, face_locations=locs_arg, model="small")
                except Exception:
                    if primary_failed:
                        raise
                    return []

        if not raw:
            return []

        normalized: list[LandmarkMap] = []
        for face_lm in raw:
            if not isinstance(face_lm, dict):
                continue
            normalized.append(
                {
                    str(feature): [(int(pt[0]), int(pt[1])) for pt in points]
                    for feature, points in face_lm.items()
                }
            )
        return normalized

    def encode_faces_rgb(
        self,
        rgb_frame: np.ndarray,
        locations: Sequence[FaceBox],
    ) -> list[np.ndarray]:
        """Compute 128-d embeddings for detected face bounding boxes on an RGB frame."""
        with _DLIB_LOCK:
            backend = self.ensure_ready()
            raw_encodings = backend.face_encodings(rgb_frame, locations)
        return [np.asarray(enc, dtype=np.float64) for enc in raw_encodings]

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        known_encodings: np.ndarray,
        tolerance: float,
        *,
        enhance_fallback: bool = True,
    ) -> AnalysisResult:
        """Downscale ``frame_bgr`` by ``detect_scale`` and classify every detected face.

        Runs standard HOG detection first (zero extra cost in normal lighting). If
        standard detection finds 0 faces OR finds unknown face(s) without recognizing
        the owner (backlit/low-contrast scenario), runs a CLAHE-enhanced fallback HOG
        pass, merges non-overlapping boxes (IoU < 0.4), and computes their 128-d
        encodings from the original unenhanced RGB pixels.
        """
        backend = self.ensure_ready()
        small = _resize_frame(frame_bgr, self._detect_scale)
        rgb = _bgr_to_rgb(small)
        locations = self.detect_locations_rgb(rgb)

        detections: list[FaceDetection] = []
        owner_present = False
        unknown_present = False
        inv_scale = 1.0 / self._detect_scale

        def _classify_boxes(boxes: Sequence[FaceBox]) -> None:
            nonlocal owner_present, unknown_present
            if not boxes:
                return
            encodings = self.encode_faces_rgb(rgb, boxes)
            for enc, loc in zip(encodings, boxes, strict=False):
                distances = np.asarray(
                    backend.face_distance(known_encodings, enc), dtype=np.float64
                )
                min_dist = float(distances.min()) if distances.size else float("inf")
                is_known = min_dist < tolerance

                top, right, bottom, left = loc
                full_loc: FaceBox = (
                    int(top * inv_scale),
                    int(right * inv_scale),
                    int(bottom * inv_scale),
                    int(left * inv_scale),
                )
                detections.append(
                    FaceDetection(location=full_loc, is_known=is_known, min_distance=min_dist)
                )
                if is_known:
                    owner_present = True
                else:
                    unknown_present = True

        _classify_boxes(locations)

        if enhance_fallback and (not locations or (unknown_present and not owner_present)):
            enhanced_rgb = enhance_low_contrast_rgb(rgb)
            extra_candidates = self.detect_locations_rgb(enhanced_rgb)
            new_locations = _merge_non_overlapping_boxes(
                locations, extra_candidates, iou_threshold=0.4
            )
            _classify_boxes(new_locations)

        return AnalysisResult(
            detections=tuple(detections),
            owner_present=owner_present,
            unknown_present=unknown_present,
            face_count=len(detections),
        )

    def confirm_full_res(
        self,
        frame_bgr: np.ndarray,
        known_encodings: np.ndarray,
        tolerance: float,
        *,
        require_no_owner: bool = True,
        enhance_fallback: bool = True,
    ) -> tuple[bool, bool]:
        """Re-check a lock candidate at full resolution.

        Returns ``(still_unknown, owner_recognized)`` so callers only extend
        ``owner_grace`` when the owner was genuinely recognized at full resolution
        (never on a phantom no-face frame).

        When ``enhance_fallback=True`` and
        ``(not any_owner) if require_no_owner else (not any_unknown)``, runs a
        full-resolution CLAHE rescue detection pass and classifies newly discovered
        non-overlapping boxes using encodings strictly from the original unenhanced
        RGB frame so backlit owners are never falsely locked out and backlit
        intruders / shoulder-surfers are not dropped (while confirmed owner-only
        frames in ``intruder_guard`` skip redundant CLAHE inference).
        """
        backend = self.ensure_ready()
        rgb = _bgr_to_rgb(frame_bgr)
        locations = self.detect_locations_rgb(rgb, upsample=1)

        any_owner = False
        any_unknown = False
        if locations:
            encodings = self.encode_faces_rgb(rgb, locations)
            for enc in encodings:
                distances = np.asarray(
                    backend.face_distance(known_encodings, enc), dtype=np.float64
                )
                min_dist = float(distances.min()) if distances.size else float("inf")
                if min_dist < tolerance:
                    any_owner = True
                else:
                    any_unknown = True

        if enhance_fallback and ((not any_owner) if require_no_owner else (not any_unknown)):
            enhanced_rgb = enhance_low_contrast_rgb(rgb)
            extra_candidates = self.detect_locations_rgb(enhanced_rgb, upsample=1)
            new_locations = _merge_non_overlapping_boxes(
                locations, extra_candidates, iou_threshold=0.4
            )
            if new_locations:
                rescue_encodings = self.encode_faces_rgb(rgb, new_locations)
                for enc in rescue_encodings:
                    distances = np.asarray(
                        backend.face_distance(known_encodings, enc), dtype=np.float64
                    )
                    min_dist = float(distances.min()) if distances.size else float("inf")
                    if min_dist < tolerance:
                        any_owner = True
                    else:
                        any_unknown = True

        if require_no_owner:
            return (not any_owner) and any_unknown, any_owner
        return any_unknown, any_owner

    def still_unknown_at_full_res(
        self,
        frame_bgr: np.ndarray,
        known_encodings: np.ndarray,
        tolerance: float,
        *,
        require_no_owner: bool = True,
    ) -> bool:
        """Re-check a lock candidate on the full-resolution frame to prevent false locks.

        When ``require_no_owner=True`` (Intruder Guard / Walk-Away intruder), returns
        True only if at least one face is resolvable at full resolution AND none of
        the detected faces match the enrolled owner (``distance < tolerance``).

        When ``require_no_owner=False`` (Shoulder-Surf Shield), returns True if at
        least one detected face at full resolution is unrecognized even when the owner
        is also present in frame.
        """
        still_unknown, _ = self.confirm_full_res(
            frame_bgr,
            known_encodings,
            tolerance,
            require_no_owner=require_no_owner,
        )
        return still_unknown


def _still_unknown_at_full_res(
    frame_bgr: np.ndarray,
    known_encodings: np.ndarray,
    tolerance: float,
    *,
    recognizer: FaceRecognizer | None = None,
    require_no_owner: bool = True,
) -> bool:
    """Module-level full-resolution confirmation helper mirroring original ``faceguard.py``."""
    active = recognizer if recognizer is not None else FaceRecognizer()
    return active.still_unknown_at_full_res(
        frame_bgr,
        known_encodings,
        tolerance,
        require_no_owner=require_no_owner,
    )
