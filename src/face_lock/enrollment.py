"""Strict single-face enrollment validation shared by CLI and Milestone 3's guided UI."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

import numpy as np

from face_lock.camera import open_camera
from face_lock.config import DEFAULT_ENCODINGS_PATH
from face_lock.storage import ENCODING_DIM, save_encodings

FaceBox = tuple[int, int, int, int]
PREVIEW_WIDTH = 480


class EnrollmentStatus(str, Enum):
    """Structured outcome of validating a single enrollment frame."""

    OK = "ok"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    WRONG_POSE = "wrong_pose"
    ENCODING_FAILED = "encoding_failed"


def estimate_head_yaw(
    landmarks: Mapping[str, Sequence[tuple[int, int]]],
    *,
    mirrored: bool = False,
) -> float | None:
    """Estimate normalized horizontal head yaw in mirror space, clamped to ``[-1.0, 1.0]``.

    Sign convention (mirror space, matching a real mirror / flipped preview):
      - ``yaw < 0``: user turned head **LEFT** (looking toward left edge of screen)
      - ``yaw ≈ 0``: user looking **CENTER** (straight ahead)
      - ``yaw > 0``: user turned head **RIGHT** (looking toward right edge of screen)

    Geometry derivation:
      - In a **raw (unflipped)** webcam frame (``mirrored=False``), image ``+x`` points
        toward the user's anatomical left (right edge of the raw frame). When the user
        turns their head to **their left**, their nose tip shifts toward larger ``x``
        relative to the jaw midpoint (``raw_yaw > 0``). Negating ``raw_yaw``
        (``yaw = -raw_yaw``) maps a user-left turn to ``yaw < 0`` and user-right to
        ``yaw > 0``.
      - In a **horizontally flipped** preview frame (``mirrored=True``), image ``+x``
        already points toward the user's right, so ``raw_yaw`` already carries
        mirror-space sign (user-left → smaller ``x`` → ``raw_yaw < 0``).
    """
    if not landmarks:
        return None

    nose_tip = landmarks.get("nose_tip")
    if not nose_tip:
        return None

    nose_x = sum(float(x) for x, _ in nose_tip) / len(nose_tip)
    raw_yaw: float | None = None

    # Preferred (68-point model="large"): nose tip offset relative to jaw contour extrema.
    chin = landmarks.get("chin")
    if chin and len(chin) >= 2:
        face_left_x = min(float(x) for x, _ in chin)
        face_right_x = max(float(x) for x, _ in chin)
        face_width = face_right_x - face_left_x
        if face_width > 0.0:
            face_mid_x = (face_left_x + face_right_x) / 2.0
            raw_yaw = (nose_x - face_mid_x) / max(face_width / 2.0, 1.0)

    # Fallback (5-point model="small"): nose tip offset relative to left/right eye midpoint.
    if raw_yaw is None:
        left_eye = landmarks.get("left_eye")
        right_eye = landmarks.get("right_eye")
        if left_eye and right_eye:
            left_eye_x = sum(float(x) for x, _ in left_eye) / len(left_eye)
            right_eye_x = sum(float(x) for x, _ in right_eye) / len(right_eye)
            eye_span = abs(right_eye_x - left_eye_x)
            if eye_span > 0.0:
                eye_mid_x = (left_eye_x + right_eye_x) / 2.0
                raw_yaw = (nose_x - eye_mid_x) / max(eye_span, 1.0)

    if raw_yaw is None or not math.isfinite(raw_yaw):
        return None

    yaw = raw_yaw if mirrored else -raw_yaw
    return max(-1.0, min(1.0, yaw))


def classify_pose(
    yaw: float,
    *,
    baseline_yaw: float | None = None,
    center_tolerance: float = 0.16,
    turn_threshold: float = 0.10,
) -> str:
    """Classify mirror-space head ``yaw`` into ``"center"``, ``"left"``, or ``"right"``.

    - Before center calibration (``baseline_yaw is None``): compares ``yaw`` directly
      against ``center_tolerance`` (``abs(yaw) <= center_tolerance`` → ``"center"``).
    - After center calibration (``baseline_yaw`` is a float): evaluates
      ``delta = yaw - baseline_yaw`` against ``turn_threshold``:
      ``delta <= -turn_threshold`` → ``"left"``,
      ``delta >= turn_threshold`` → ``"right"``,
      otherwise → ``"center"``.
    """
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
        raise ValueError(f"yaw must be a finite number, got {yaw!r}")

    if baseline_yaw is None:
        if abs(yaw) <= center_tolerance:
            return "center"
        return "left" if yaw < -center_tolerance else "right"

    if (
        isinstance(baseline_yaw, bool)
        or not isinstance(baseline_yaw, (int, float))
        or not math.isfinite(baseline_yaw)
    ):
        raise ValueError(f"baseline_yaw must be a finite number or None, got {baseline_yaw!r}")

    delta = float(yaw) - float(baseline_yaw)
    if delta <= -turn_threshold:
        return "left"
    if delta >= turn_threshold:
        return "right"
    return "center"


@dataclass(frozen=True)
class EnrollmentFrameResult:
    """Validation result for one candidate enrollment frame."""

    status: EnrollmentStatus
    face_count: int
    locations: tuple[FaceBox, ...]
    encoding: np.ndarray | None = None
    message: str = ""

    @property
    def accepted(self) -> bool:
        return self.status == EnrollmentStatus.OK and self.encoding is not None


class FaceDetectorProtocol(Protocol):
    """Minimal face detection + encoding interface for dependency injection and testing."""

    def detect_locations_rgb(self, rgb_frame: np.ndarray) -> list[FaceBox]:
        ...

    def encode_faces_rgb(
        self,
        rgb_frame: np.ndarray,
        locations: Sequence[FaceBox],
    ) -> list[np.ndarray]:
        ...


def _bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert a 3-channel BGR NumPy image to contiguous RGB without requiring cv2 for mocks."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        raise ValueError(f"Expected 3-channel BGR image array, got shape {frame_bgr.shape}.")
    return np.ascontiguousarray(frame_bgr[:, :, 2::-1])


def validate_enrollment_frame(
    frame_bgr: np.ndarray,
    *,
    detector: FaceDetectorProtocol | None = None,
) -> EnrollmentFrameResult:
    """Validate an enrollment frame: accept ONLY when exactly one face is detected.

    Returns:
      - ``EnrollmentStatus.NO_FACE`` when 0 faces are found.
      - ``EnrollmentStatus.MULTIPLE_FACES`` when >1 faces are found (bystanders rejected).
      - ``EnrollmentStatus.OK`` with a 128-d float64 encoding when exactly 1 face is found.
      - ``EnrollmentStatus.ENCODING_FAILED`` if encoding extraction fails or yields non-finite data.
    """
    active_detector: FaceDetectorProtocol
    if detector is None:
        from face_lock.recognizer import FaceRecognizer

        active_detector = FaceRecognizer()
    else:
        active_detector = detector

    rgb = _bgr_to_rgb(frame_bgr)
    locations = [tuple(int(v) for v in box) for box in active_detector.detect_locations_rgb(rgb)]
    face_count = len(locations)

    if face_count == 0:
        return EnrollmentFrameResult(
            status=EnrollmentStatus.NO_FACE,
            face_count=0,
            locations=(),
            encoding=None,
            message="No face detected. Center your face in front of the camera.",
        )

    if face_count > 1:
        return EnrollmentFrameResult(
            status=EnrollmentStatus.MULTIPLE_FACES,
            face_count=face_count,
            locations=tuple(locations),  # type: ignore[arg-type]
            encoding=None,
            message=(
                f"Detected {face_count} faces — bystanders are rejected during enrollment. "
                "Ensure only your face is visible."
            ),
        )

    encodings = active_detector.encode_faces_rgb(rgb, locations)  # type: ignore[arg-type]
    if len(encodings) != 1:
        return EnrollmentFrameResult(
            status=EnrollmentStatus.ENCODING_FAILED,
            face_count=1,
            locations=tuple(locations),  # type: ignore[arg-type]
            encoding=None,
            message="Could not extract a clean face encoding — hold still and try again.",
        )

    vec = np.asarray(encodings[0], dtype=np.float64)
    if vec.shape != (ENCODING_DIM,) or not bool(np.all(np.isfinite(vec))):
        return EnrollmentFrameResult(
            status=EnrollmentStatus.ENCODING_FAILED,
            face_count=1,
            locations=tuple(locations),  # type: ignore[arg-type]
            encoding=None,
            message="Extracted face encoding was invalid — please retry capture.",
        )

    return EnrollmentFrameResult(
        status=EnrollmentStatus.OK,
        face_count=1,
        locations=tuple(locations),  # type: ignore[arg-type]
        encoding=vec,
        message="Face captured.",
    )


class EnrollmentSession:
    """Stateful helper accumulating validated single-face captures for CLI or UI enrollment."""

    def __init__(self, *, detector: FaceDetectorProtocol | None = None) -> None:
        self._detector = detector
        self._encodings: list[np.ndarray] = []

    @property
    def count(self) -> int:
        return len(self._encodings)

    @property
    def encodings(self) -> list[np.ndarray]:
        return [enc.copy() for enc in self._encodings]

    def reset(self) -> None:
        self._encodings.clear()

    def capture_frame(self, frame_bgr: np.ndarray) -> EnrollmentFrameResult:
        """Validate ``frame_bgr`` and append its encoding only if exactly one face is found."""
        result = validate_enrollment_frame(frame_bgr, detector=self._detector)
        if result.accepted and result.encoding is not None:
            self._encodings.append(result.encoding)
        return result

    def save(self, path: Path = DEFAULT_ENCODINGS_PATH) -> Path:
        """Persist all accepted encodings to ``.npz`` storage."""
        return save_encodings(self._encodings, path=path)


def run_cli_enrollment(
    *,
    encodings_path: Path = DEFAULT_ENCODINGS_PATH,
    camera_index: int = 0,
    detector: FaceDetectorProtocol | None = None,
    max_consecutive_read_failures: int = 50,
) -> Path:
    """Interactive OpenCV CLI enrollment enforcing strict single-face capture."""
    import cv2

    from face_lock.recognizer import FaceRecognizer

    active_detector = detector if detector is not None else FaceRecognizer()
    # Eagerly verify recognition engine imports before opening camera window.
    if isinstance(active_detector, FaceRecognizer):
        active_detector.ensure_ready()

    print("\n╔══════════════════════════════╗")
    print("║    FaceLock — Enrollment     ║")
    print("╚══════════════════════════════╝")
    print("Ensure ONLY your face is in frame.")
    print("Press SPACE to capture (aim for 6–10 captures, various angles).")
    print("Press Q when done.\n")

    cap = open_camera(camera_index)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise RuntimeError(
            "Cannot open camera. Check OS camera permissions and ensure no other app is using it."
        )

    window_name = "FaceLock — Enrollment"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    session = EnrollmentSession(detector=active_detector)
    consecutive_failures = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if consecutive_failures >= max_consecutive_read_failures:
                    raise RuntimeError(
                        f"Camera read failed {consecutive_failures} consecutive times "
                        "during enrollment."
                    )
                time.sleep(0.05)
                continue
            consecutive_failures = 0

            rgb = _bgr_to_rgb(frame)
            locations = active_detector.detect_locations_rgb(rgb)

            display = frame.copy()
            face_count = len(locations)
            if face_count == 1:
                box_color = (0, 220, 90)
                hint = f"Captured: {session.count} | Ready (SPACE=snap, Q=save)"
            elif face_count > 1:
                box_color = (0, 60, 255)
                hint = f"Captured: {session.count} | {face_count} faces! Only 1 allowed"
            else:
                box_color = (180, 180, 180)
                hint = f"Captured: {session.count} | No face detected"

            for top, right, bottom, left in locations:
                cv2.rectangle(display, (left, top), (right, bottom), box_color, 2)

            cv2.putText(
                display,
                hint,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                box_color,
                2,
            )
            h, w = display.shape[:2]
            preview = cv2.resize(display, (PREVIEW_WIDTH, max(1, int(h * PREVIEW_WIDTH / w))))
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                result = session.capture_frame(frame)
                if result.accepted:
                    print(f"  ✓ Captured #{session.count}")
                else:
                    print(f"  ✗ {result.message}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if session.count == 0:
        raise RuntimeError("No valid single-face captures recorded — enrollment cancelled.")

    saved = session.save(path=encodings_path)
    print(f"\n✅ Saved {session.count} face encodings → {saved}")
    print("Run `face-lock` (or `python3 faceguard.py`) to start monitoring.\n")
    return saved
