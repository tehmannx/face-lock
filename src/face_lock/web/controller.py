"""Thread-safe application controller coordinating MonitorEngine and 3-angle enrollment.

Guarantees single-owner camera access so camera index 0 is never double-opened
(critical on Windows DirectShow/MSMF), persists validated config atomically,
masks Telegram bot tokens in all public payloads, and hot-reloads ``.npz``
encodings immediately on enrollment completion.
"""

from __future__ import annotations

import contextlib
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from face_lock.camera import list_cameras
from face_lock.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_ENCODINGS_PATH,
    DEFAULT_SNAPSHOTS_DIR,
    LEGACY_ENCODINGS_PATH,
    AppConfig,
    ConfigError,
    load_config_with_sources,
    save_config,
)
from face_lock.enrollment import (
    EnrollmentStatus,
    classify_pose,
    estimate_head_yaw,
)
from face_lock.i18n import resolve_language, translate
from face_lock.lockers import ScreenLocker, UnsupportedPlatformError, get_screen_locker
from face_lock.monitor import (
    MonitorEngine,
    MonitorEvent,
    _default_camera_factory,
    _FrameGrabber,
)
from face_lock.notifier import (
    NotificationResult,
    TelegramNotifier,
    discover_telegram_chat,
)
from face_lock.recognizer import FaceEngineImportError, FaceRecognizer
from face_lock.snapshots import SnapshotStore
from face_lock.state_machine import EngineState, GuardMode
from face_lock.storage import (
    ENCODING_DIM,
    BiometricStorageError,
    EnrollmentNotFoundError,
    LegacyEnrollmentError,
    delete_encodings,
    has_legacy_encodings,
    load_encodings,
    save_encodings,
)

logger = logging.getLogger(__name__)

ENROLLMENT_POSES: tuple[str, ...] = ("center", "left", "right")
ENROLLMENT_ANGLES: tuple[str, ...] = ENROLLMENT_POSES
ENROLLMENT_SAMPLES_PER_POSE: int = 2
ENROLLMENT_TARGET_SAMPLES: int = len(ENROLLMENT_POSES) * ENROLLMENT_SAMPLES_PER_POSE
ENROLLMENT_CENTER_PREVIEW_TOLERANCE: float = 0.16
ENROLLMENT_CENTER_CAPTURE_TOLERANCE: float = 0.18
ENROLLMENT_TURN_THRESHOLD: float = 0.10
ENROLLMENT_PREVIEW_MAX_WIDTH: int = 640
SNAPSHOT_FILENAME_RE = re.compile(r"\Aintruder_\d{8}_\d{6}_\d{6}(?:_\d{3})?\.jpg\Z")
MAX_BULK_DELETE_SNAPSHOTS = 200
EVENT_HISTORY_LIMIT = 25


class ControllerError(RuntimeError):
    """Raised when a controller operation cannot be completed in the current state."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def mask_token(token: str) -> str:
    """Return a non-sensitive masked display string for a Telegram bot token."""
    cleaned = token.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 4:
        return "••••"
    return f"••••{cleaned[-4:]}"


def _encode_jpeg(frame: np.ndarray, *, quality: int = 80) -> bytes | None:
    import cv2

    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return encoded.tobytes()


def _downscale_for_preview(
    frame: np.ndarray, *, max_width: int = ENROLLMENT_PREVIEW_MAX_WIDTH
) -> tuple[np.ndarray, float]:
    """Downscale only frames wider than ``max_width`` so 480p/640p side turns stay sharp."""
    height, width = frame.shape[:2]
    if width <= max_width or width <= 0 or height <= 0:
        return frame, 1.0
    import cv2

    scale = max_width / float(width)
    resized = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    return resized, scale


def _annotate_enrollment_preview(
    mirrored_frame: np.ndarray,
    locations: list[tuple[int, int, int, int]],
    scale: float,
    *,
    in_target_pose: bool = False,
) -> np.ndarray:
    """Draw crisp bounding boxes on the mirrored enrollment preview frame.

    Colors (BGR):
      - Emerald ``(129, 185, 16)`` when 1 face is in the target pose.
      - Sky-blue ``(248, 189, 56)`` when 1 face is detected and waiting to turn.
      - Red ``(68, 68, 239)`` when >1 faces are detected (bystanders blocked).
    """
    try:
        import cv2
    except Exception:
        return mirrored_frame

    annotated = mirrored_frame.copy()
    inv_scale = 1.0 / scale if scale > 0 else 1.0
    face_count = len(locations)
    if face_count == 1:
        color = (129, 185, 16) if in_target_pose else (248, 189, 56)
    else:
        color = (68, 68, 239)

    for top, right, bottom, left in locations:
        t = int(top * inv_scale)
        r = int(right * inv_scale)
        b = int(bottom * inv_scale)
        lf = int(left * inv_scale)
        cv2.rectangle(annotated, (lf, t), (r, b), color, 2)

    if face_count > 1:
        cv2.putText(
            annotated,
            "Multiple faces - bystanders blocked",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (68, 68, 239),
            2,
        )
    return annotated


def _annotate_monitor_preview(
    frame_bgr: np.ndarray,
    detections: tuple[tuple[tuple[int, int, int, int], bool], ...],
) -> np.ndarray:
    """Mirror a live monitor frame and draw crisp color-coded bounding boxes only.

    Uses emerald BGR ``(129, 185, 16)`` for recognized owner and red ``(68, 68, 239)``
    for unrecognized faces, with zero text overlays so every UI language renders cleanly.
    """
    try:
        import cv2

        mirrored = cv2.flip(frame_bgr, 1)
    except Exception:
        mirrored = frame_bgr[:, ::-1, :].copy()

    if not detections:
        return mirrored

    try:
        import cv2
    except Exception:
        return mirrored

    height, width = mirrored.shape[:2]
    if width <= 0 or height <= 0:
        return mirrored

    annotated = mirrored.copy()
    for (top, right, bottom, left), is_known in detections:
        m_left = max(0, min(width - 1, width - int(right)))
        m_right = max(0, min(width - 1, width - int(left)))
        m_top = max(0, min(height - 1, int(top)))
        m_bottom = max(0, min(height - 1, int(bottom)))
        color = (129, 185, 16) if is_known else (68, 68, 239)
        cv2.rectangle(annotated, (m_left, m_top), (m_right, m_bottom), color, 2)
    return annotated


class FaceLockController:
    """Central coordinator shared by the local web UI and system tray."""

    def __init__(
        self,
        *,
        config_path: Path = DEFAULT_CONFIG_PATH,
        encodings_path: Path = DEFAULT_ENCODINGS_PATH,
        snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
        camera_override: int | None = None,
        recognizer: FaceRecognizer | None = None,
        locker: ScreenLocker | None = None,
        camera_factory: Callable[[int], Any] | None = None,
        urlopen: Callable[..., Any] | None = None,
        chat_discoverer: Callable[[str], dict[str, Any]] | None = None,
        clock: Callable[[], float] | None = None,
        on_status_change: Callable[[], None] | None = None,
        annotate_preview: bool = True,
    ) -> None:
        self._config_path = Path(config_path)
        self._encodings_path = Path(encodings_path)
        self._snapshots_dir = Path(snapshots_dir)
        self._recognizer = recognizer if recognizer is not None else FaceRecognizer()
        self._uses_default_camera_factory = camera_factory is None
        self._camera_factory = (
            _default_camera_factory if camera_factory is None else camera_factory
        )
        self._urlopen = urlopen
        self._chat_discoverer = chat_discoverer
        self._clock = time.monotonic if clock is None else clock
        self._on_status_change = on_status_change
        self._annotate_preview = annotate_preview

        loaded_cfg = load_config_with_sources(self._config_path)
        self._config: AppConfig = loaded_cfg.config
        self._persisted_tg_token: str = loaded_cfg.persisted_telegram_token
        self._persisted_tg_chat_id: str = loaded_cfg.persisted_telegram_chat_id
        self._tg_token_from_env: bool = loaded_cfg.tg_token_from_env
        self._tg_chat_id_from_env: bool = loaded_cfg.tg_chat_id_from_env
        if camera_override is not None:
            self._config.camera_index = camera_override
            self._config.validate()

        self._locker: ScreenLocker | None = locker
        self._locker_error: str = ""
        if self._locker is None:
            try:
                self._locker = get_screen_locker()
            except UnsupportedPlatformError as exc:
                self._locker_error = str(exc)

        self._snapshot_store = SnapshotStore(
            directory=self._snapshots_dir,
            max_snapshots=self._config.max_snapshots,
        )

        # Lock hierarchy (strictly deadlock-free):
        #   - _camera_lock  -> _op_lock -> _events_lock
        #   - _capture_lock -> _op_lock -> _events_lock
        # _camera_lock and _capture_lock are NEVER nested inside each other.
        # _camera_lock serializes hardware camera probing (list_cameras) against
        # camera-opening lifecycle mutations (arm, start_enrollment, camera_index
        # switches); get_status() and get_preview_jpeg() NEVER acquire _camera_lock.
        # _capture_lock serializes enrollment recognition/encoding calls.
        self._camera_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._op_lock = threading.RLock()
        self._events_lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_HISTORY_LIMIT)

        self._known_encodings: np.ndarray | None = None
        self._engine: MonitorEngine | None = None
        self._cameras_cache: list[dict[str, Any]] | None = None
        self._last_error: str = self._locker_error
        self._last_lock_reason: str | None = None
        self._last_lock_time: float | None = None

        # Guided 3-pose (Center -> Slight Left -> Slight Right) enrollment state
        # (mutually exclusive with MonitorEngine so camera 0 is never double-opened).
        self._enrolling: bool = False
        self._enrollment_gen: int = 0
        self._enrollment_grabber: _FrameGrabber | None = None
        self._enrollment_pose_vectors: dict[str, list[np.ndarray]] = {
            pose: [] for pose in ENROLLMENT_POSES
        }
        self._enrollment_center_yaws: list[float] = []
        self._enrollment_baseline_yaw: float | None = None
        self._enrollment_live_face_count: int | None = None
        self._enrollment_live_yaw: float | None = None
        self._enrollment_live_relative_yaw: float | None = None
        self._enrollment_live_pose: str | None = None

        self._reload_encodings_locked()
        self._record_event("ready", "FaceLock dashboard initialized.")

        # Dedicated asynchronous notifier thread so MonitorEngine events never
        # synchronously re-enter FaceLockTray.refresh() -> controller.get_status()
        # while _op_lock is held (eliminates AB-BA and stop()-join deadlocks).
        self._notify_event = threading.Event()
        self._notify_stop = threading.Event()
        self._notify_thread: threading.Thread | None = None
        if self._on_status_change is not None:
            self._notify_thread = threading.Thread(
                target=self._status_notify_loop,
                name="face-lock-status-notifier",
                daemon=True,
            )
            self._notify_thread.start()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _status_notify_loop(self) -> None:
        while True:
            self._notify_event.wait()
            if self._notify_stop.is_set():
                return
            # Clear before calling listener so events arriving during refresh
            # coalesce into one follow-up pass without being lost.
            self._notify_event.clear()
            cb = self._on_status_change
            if cb is None:
                continue
            try:
                cb()
            except Exception:
                logger.exception("Status change callback failed.")
            if self._notify_stop.is_set():
                return

    def _notify_status_change(self) -> None:
        if self._on_status_change is None or self._notify_stop.is_set():
            return
        self._notify_event.set()

    def _record_event(self, kind: str, message: str, **details: Any) -> None:
        entry = {
            "kind": kind,
            "message": message,
            "timestamp": time.time(),
            "time_iso": datetime.now().isoformat(timespec="seconds"),
            "details": details,
        }
        with self._events_lock:
            self._events.appendleft(entry)

    def _handle_monitor_event(self, event: MonitorEvent) -> None:
        self._record_event(event.kind, event.message, **event.details)
        if event.kind in (
            "state_changed",
            "armed",
            "disarmed",
            "mode_changed",
            "lock_succeeded",
            "paused_for_unlock",
            "resumed",
            "camera_error",
        ):
            self._notify_status_change()

    def _make_notifier(self, cfg: AppConfig | None = None) -> TelegramNotifier:
        active = self._config if cfg is None else cfg
        return TelegramNotifier(
            token=active.telegram_token,
            chat_id=active.telegram_chat_id,
            language=resolve_language(active.language),
            urlopen=self._urlopen,
        )

    def get_resolved_language(self) -> str:
        """Return the active resolved UI/tray/Telegram language code."""
        with self._op_lock:
            configured = self._config.language
        return resolve_language(configured)

    def _reload_encodings_locked(self) -> int:
        legacy = LEGACY_ENCODINGS_PATH if self._encodings_path == DEFAULT_ENCODINGS_PATH else None
        try:
            arr = load_encodings(self._encodings_path, legacy_path=legacy)
            self._known_encodings = arr
            return int(arr.shape[0])
        except (EnrollmentNotFoundError, LegacyEnrollmentError):
            self._known_encodings = None
            return 0
        except BiometricStorageError as exc:
            self._known_encodings = None
            self._last_error = str(exc)
            return 0

    def _stop_monitor_locked(self, *, force_clear: bool = False) -> None:
        engine = self._engine
        if engine is None:
            return
        status = engine.get_status()
        if status.last_lock_reason is not None:
            self._last_lock_reason = status.last_lock_reason
        if status.last_lock_time is not None:
            self._last_lock_time = status.last_lock_time
        engine.stop(timeout=5.0)
        if engine.get_status().running:
            if force_clear:
                logger.warning(
                    "MonitorEngine worker did not stop within timeout during shutdown."
                )
                self._engine = None
                return
            raise ControllerError(
                "Monitor is still stopping; retry in a moment.",
                status_code=409,
            )
        self._engine = None

    def _reset_enrollment_state_locked(self) -> None:
        self._enrollment_pose_vectors = {pose: [] for pose in ENROLLMENT_POSES}
        self._enrollment_center_yaws = []
        self._enrollment_baseline_yaw = None
        self._enrollment_live_face_count = None
        self._enrollment_live_yaw = None
        self._enrollment_live_relative_yaw = None
        self._enrollment_live_pose = None

    def _next_target_pose_locked(self) -> str | None:
        if not self._enrolling:
            return None
        for pose in ENROLLMENT_POSES:
            if len(self._enrollment_pose_vectors[pose]) < ENROLLMENT_SAMPLES_PER_POSE:
                return pose
        return None

    def _enrollment_snapshot_locked(self) -> dict[str, Any]:
        poses = {
            pose: {
                "captured": len(self._enrollment_pose_vectors[pose]),
                "required": ENROLLMENT_SAMPLES_PER_POSE,
            }
            for pose in ENROLLMENT_POSES
        }
        captured_count = sum(len(v) for v in self._enrollment_pose_vectors.values())
        target_pose = self._next_target_pose_locked()
        all_captured = all(
            len(self._enrollment_pose_vectors[pose]) >= ENROLLMENT_SAMPLES_PER_POSE
            for pose in ENROLLMENT_POSES
        )
        return {
            "active": self._enrolling,
            "live_face_count": self._enrollment_live_face_count,
            "live_yaw": (
                round(self._enrollment_live_yaw, 4)
                if self._enrollment_live_yaw is not None
                else None
            ),
            "live_relative_yaw": (
                round(self._enrollment_live_relative_yaw, 4)
                if self._enrollment_live_relative_yaw is not None
                else None
            ),
            "live_pose": self._enrollment_live_pose,
            "baseline_yaw": (
                round(self._enrollment_baseline_yaw, 4)
                if self._enrollment_baseline_yaw is not None
                else None
            ),
            "target_pose": target_pose,
            "poses": poses,
            "captured_count": captured_count,
            "required_count": ENROLLMENT_TARGET_SAMPLES,
            "all_captured": all_captured,
        }

    def _active_camera_info_locked(self) -> tuple[int | None, tuple[int, int] | None]:
        """Return ``(camera_index, resolution)`` if a camera is currently held open."""
        if self._enrolling and self._enrollment_grabber is not None:
            return self._config.camera_index, self._enrollment_grabber.get_resolution()
        if self._engine is not None:
            info = self._engine.get_active_camera_info()
            if info is not None:
                return info
            eng_status = self._engine.get_status()
            if eng_status.running and not eng_status.paused_for_lock:
                return self._config.camera_index, None
        return None, None

    def get_cameras(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return cached or freshly probed cameras without double-opening the active camera."""
        if not refresh:
            with self._op_lock:
                if self._cameras_cache is not None:
                    return {
                        "cameras": [dict(cam) for cam in self._cameras_cache],
                        "selected_index": self._config.camera_index,
                    }

        with self._camera_lock:
            with self._op_lock:
                if not refresh and self._cameras_cache is not None:
                    return {
                        "cameras": [dict(cam) for cam in self._cameras_cache],
                        "selected_index": self._config.camera_index,
                    }
                active_index, active_resolution = self._active_camera_info_locked()

            # Probe hardware under _camera_lock (outside _op_lock) so concurrent
            # refreshes and camera-opening lifecycle mutations never double-open a
            # device or race OpenCV's global log level, while /api/status stays unblocked.
            # When using the default camera factory, pass opener=None so list_cameras()
            # uses allow_fallback=False (strict DirectShow on Windows, never MSMF).
            detected = list_cameras(
                active_index=active_index,
                active_resolution=active_resolution,
                opener=None if self._uses_default_camera_factory else self._camera_factory,
            )

            with self._op_lock:
                self._cameras_cache = [dict(cam) for cam in detected]
                return {
                    "cameras": [dict(cam) for cam in detected],
                    "selected_index": self._config.camera_index,
                }

    def _open_enrollment_grabber_locked(self, camera_index: int) -> _FrameGrabber:
        try:
            cap = self._camera_factory(camera_index)
        except Exception as exc:
            err = f"Cannot open camera index {camera_index}: {exc}"
            self._last_error = err
            raise ControllerError(err, status_code=503) from exc

        if cap is None or not cap.isOpened():
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()
            err = (
                f"Cannot open camera index {camera_index}. "
                "Check OS camera permissions and ensure no other app is using it."
            )
            self._last_error = err
            raise ControllerError(err, status_code=503)

        grabber = _FrameGrabber(cap)
        grabber.wait_ready(timeout=1.5)
        return grabber

    def _close_enrollment_grabber_locked(self) -> None:
        grabber = self._enrollment_grabber
        self._enrollment_grabber = None
        self._enrollment_live_face_count = None
        self._enrollment_live_yaw = None
        self._enrollment_live_relative_yaw = None
        self._enrollment_live_pose = None
        if grabber is not None:
            grabber.stop()

    def _create_monitor_engine_locked(self) -> MonitorEngine:
        if self._known_encodings is None:
            raise ControllerError(
                "No enrolled face profile found. Complete Face Enrollment first.",
                status_code=400,
            )
        if self._locker is None:
            raise ControllerError(
                self._locker_error or "No screen locker available for this platform.",
                status_code=500,
            )
        return MonitorEngine(
            self._known_encodings,
            self._config,
            recognizer=self._recognizer,
            locker=self._locker,
            snapshot_store=self._snapshot_store,
            notifier=self._make_notifier(),
            on_event=self._handle_monitor_event,
            clock=self._clock,
            camera_factory=self._camera_factory,
            annotate_preview=False,
        )

    # ------------------------------------------------------------------
    # Public status & preview
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        """Return a JSON-serializable status snapshot (never includes raw secrets)."""
        with self._op_lock:
            engine = self._engine
            eng_status = engine.get_status() if engine is not None else None
            enrolling = self._enrolling
            enrolled = self._known_encodings is not None and int(self._known_encodings.shape[0]) > 0
            encodings_count = int(self._known_encodings.shape[0]) if enrolled else 0
            enrollment_info = self._enrollment_snapshot_locked()
            cfg = replace(self._config)
            last_error = self._last_error
            last_lock_reason = self._last_lock_reason
            last_lock_time = self._last_lock_time

        if enrolling:
            state_str = "enrolling"
            armed = False
            running = False
            paused_for_lock = False
            camera_state = "enrolling"
            unknown_streak = 0
        elif eng_status is not None and eng_status.running:
            running = True
            paused_for_lock = eng_status.paused_for_lock
            unknown_streak = eng_status.unknown_streak
            if eng_status.last_lock_reason is not None:
                last_lock_reason = eng_status.last_lock_reason
            if eng_status.last_lock_time is not None:
                last_lock_time = eng_status.last_lock_time
            if eng_status.last_error:
                last_error = eng_status.last_error

            if eng_status.paused_for_lock:
                state_str = "locked"
                armed = True
                camera_state = "paused"
            elif eng_status.state == EngineState.CAMERA_ERROR:
                state_str = "camera_error"
                armed = False
                camera_state = "error"
            elif eng_status.state == EngineState.ARMED:
                state_str = "armed"
                armed = True
                camera_state = "active"
            else:
                state_str = "disarmed"
                armed = False
                camera_state = "idle"
        else:
            state_str = "disarmed"
            armed = False
            running = False
            paused_for_lock = False
            camera_state = "idle"
            unknown_streak = 0

        streak_limit = (
            cfg.shoulder_surf_streak
            if cfg.mode == GuardMode.SHOULDER_SURF
            else cfg.streak_limit
        )
        with self._events_lock:
            events = list(self._events)

        return {
            "state": state_str,
            "armed": armed,
            "running": running,
            "enrolling": enrolling,
            "paused_for_lock": paused_for_lock,
            "mode": cfg.mode.value,
            "enrolled": enrolled,
            "encodings_count": encodings_count,
            "has_legacy_encodings": (
                has_legacy_encodings(LEGACY_ENCODINGS_PATH)
                if self._encodings_path == DEFAULT_ENCODINGS_PATH
                else False
            ),
            "camera_state": camera_state,
            "unknown_streak": unknown_streak,
            "streak_limit": streak_limit,
            "last_lock_reason": last_lock_reason,
            "last_lock_time": last_lock_time,
            "last_error": last_error,
            "language": cfg.language,
            "resolved_language": resolve_language(cfg.language),
            "tg_configured": bool(cfg.telegram_token and cfg.telegram_chat_id),
            "tg_token_masked": mask_token(cfg.telegram_token),
            "tg_chat_id": cfg.telegram_chat_id,
            "enrollment": enrollment_info,
            "events": events,
        }

    def get_preview_jpeg(self) -> bytes | None:
        """Return a single JPEG frame when camera is active, or None when idle/paused."""
        with self._op_lock:
            if self._enrolling:
                grabber = self._enrollment_grabber
                if grabber is None:
                    return None
                ok, frame = grabber.read()
                if not ok or frame is None:
                    return None
                enrolling_frame: np.ndarray | None = frame
                enrollment_gen: int = self._enrollment_gen
                target_pose: str | None = self._next_target_pose_locked()
                engine: MonitorEngine | None = None
            else:
                enrolling_frame = None
                enrollment_gen = -1
                target_pose = None
                engine = self._engine

        if enrolling_frame is not None:
            # Mirror horizontally so left/right head turns feel natural, then run
            # live face + 68-point landmark detection and JPEG encoding completely
            # outside _op_lock so slow webcam frames never starve other API calls.
            try:
                import cv2

                mirrored = cv2.flip(enrolling_frame, 1)
            except Exception:
                mirrored = enrolling_frame[:, ::-1, :].copy()

            detected_locs: list[tuple[int, int, int, int]] = []
            detected_count: int | None = None
            live_yaw: float | None = None
            live_relative_yaw: float | None = None
            live_pose: str | None = None
            scale = 1.0
            if not self._capture_lock.acquire(blocking=False):
                # Active enrollment capture already holds _capture_lock: skip
                # redundant dlib detection for this tick and return immediately.
                return _encode_jpeg(mirrored, quality=80)
            try:
                small, scale = _downscale_for_preview(
                    mirrored, max_width=ENROLLMENT_PREVIEW_MAX_WIDTH
                )
                rgb = np.ascontiguousarray(small[:, :, 2::-1])
                detected_locs = self._recognizer.detect_locations_rgb(rgb)
                detected_count = len(detected_locs)
                if detected_count == 1:
                    landmarks_list = self._recognizer.detect_landmarks_rgb(
                        rgb, face_locations=detected_locs, model="large"
                    )
                    if landmarks_list:
                        live_yaw = estimate_head_yaw(landmarks_list[0], mirrored=True)
            except Exception:
                pass
            finally:
                self._capture_lock.release()

            if detected_count is not None:
                with self._op_lock:
                    if self._enrolling and self._enrollment_gen == enrollment_gen:
                        latest_baseline = self._enrollment_baseline_yaw
                        target_pose = self._next_target_pose_locked()
                        if live_yaw is not None:
                            eff_baseline = 0.0 if latest_baseline is None else latest_baseline
                            live_relative_yaw = live_yaw - eff_baseline
                            live_pose = classify_pose(
                                live_yaw,
                                baseline_yaw=latest_baseline,
                                center_tolerance=ENROLLMENT_CENTER_PREVIEW_TOLERANCE,
                                turn_threshold=ENROLLMENT_TURN_THRESHOLD,
                            )
                        self._enrollment_live_face_count = detected_count
                        self._enrollment_live_yaw = live_yaw
                        self._enrollment_live_relative_yaw = live_relative_yaw
                        self._enrollment_live_pose = live_pose

            in_target_pose = (
                detected_count == 1
                and live_pose is not None
                and (target_pose is None or live_pose == target_pose)
            )
            annotated = _annotate_enrollment_preview(
                mirrored, detected_locs, scale, in_target_pose=in_target_pose
            )
            return _encode_jpeg(annotated, quality=80)

        if engine is None:
            return None

        frame, detections = engine.get_latest_frame_and_detections()
        if frame is None:
            return None
        annotated_monitor = (
            _annotate_monitor_preview(frame, detections)
            if self._annotate_preview
            else frame
        )
        return _encode_jpeg(annotated_monitor, quality=80)

    # ------------------------------------------------------------------
    # Arm / Disarm / Mode
    # ------------------------------------------------------------------

    def arm(self) -> dict[str, Any]:
        """Start monitoring and arm protection (requires enrolled face encodings)."""
        with self._camera_lock, self._op_lock:
            if self._enrolling:
                raise ControllerError(
                    "Finish or cancel face enrollment before arming.",
                    status_code=409,
                )
            if self._known_encodings is None:
                self._reload_encodings_locked()
            if self._known_encodings is None:
                raise ControllerError(
                    "No enrolled face profile found. Enroll your face first.",
                    status_code=400,
                )
            try:
                self._recognizer.ensure_ready()
            except FaceEngineImportError as exc:
                self._last_error = str(exc)
                raise ControllerError(str(exc), status_code=500) from exc

            self._last_error = ""
            if self._engine is not None and self._engine.get_status().running:
                self._engine.arm()
            else:
                self._engine = self._create_monitor_engine_locked()
                self._engine.start(armed=True)

        self._notify_status_change()
        return self.get_status()

    def disarm(self) -> dict[str, Any]:
        """Disarm protection and release the webcam cleanly."""
        with self._op_lock:
            self._stop_monitor_locked()
        self._record_event("disarmed", "Guard disarmed — camera released.")
        self._notify_status_change()
        return self.get_status()

    def set_mode(self, mode_value: str) -> dict[str, Any]:
        """Switch guard mode, persist to config.json, and apply live."""
        return self.update_config({"mode": mode_value})

    # ------------------------------------------------------------------
    # Config & Telegram
    # ------------------------------------------------------------------

    def get_public_config(self) -> dict[str, Any]:
        """Return settings with Telegram bot token strictly masked (never raw)."""
        with self._op_lock:
            cfg = replace(self._config)
            tg_token_from_env = self._tg_token_from_env
            tg_chat_id_from_env = self._tg_chat_id_from_env
        return {
            "mode": cfg.mode.value,
            "tolerance": cfg.tolerance,
            "interval": cfg.interval,
            "streak_limit": cfg.streak_limit,
            "shoulder_surf_streak": cfg.shoulder_surf_streak,
            "owner_grace": cfg.owner_grace,
            "walk_away_seconds": cfg.walk_away_seconds,
            "lock_cooldown": cfg.lock_cooldown,
            "max_snapshots": cfg.max_snapshots,
            "camera_index": cfg.camera_index,
            "language": cfg.language,
            "resolved_language": resolve_language(cfg.language),
            "tg_configured": bool(cfg.telegram_token and cfg.telegram_chat_id),
            "tg_token_set": bool(cfg.telegram_token),
            "tg_token_masked": mask_token(cfg.telegram_token),
            "tg_chat_id": cfg.telegram_chat_id,
            "tg_token_from_env": tg_token_from_env,
            "tg_chat_id_from_env": tg_chat_id_from_env,
        }

    def update_config(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate via ``AppConfig.validate()``, persist atomically, and apply live."""
        if not isinstance(payload, Mapping):
            raise ConfigError("Configuration payload must be a JSON object.")

        notify_on_error = False
        cam_ctx: Any = self._camera_lock if "camera_index" in payload else contextlib.nullcontext()
        try:
            with cam_ctx, self._op_lock:
                candidate = replace(self._config)

                if "mode" in payload:
                    candidate.mode = payload["mode"]  # type: ignore[assignment]
                if "tolerance" in payload:
                    candidate.tolerance = payload["tolerance"]
                if "interval" in payload:
                    candidate.interval = payload["interval"]
                if "streak_limit" in payload:
                    candidate.streak_limit = payload["streak_limit"]
                if "shoulder_surf_streak" in payload:
                    candidate.shoulder_surf_streak = payload["shoulder_surf_streak"]
                if "owner_grace" in payload:
                    candidate.owner_grace = payload["owner_grace"]
                if "walk_away_seconds" in payload:
                    candidate.walk_away_seconds = payload["walk_away_seconds"]
                if "lock_cooldown" in payload:
                    candidate.lock_cooldown = payload["lock_cooldown"]
                if "max_snapshots" in payload:
                    candidate.max_snapshots = payload["max_snapshots"]
                if "camera_index" in payload:
                    candidate.camera_index = payload["camera_index"]
                if "language" in payload:
                    candidate.language = payload["language"]

                persisted_tg_token = self._persisted_tg_token
                persisted_tg_chat_id = self._persisted_tg_chat_id
                tg_token_from_env = self._tg_token_from_env
                tg_chat_id_from_env = self._tg_chat_id_from_env

                chat_id_supplied = "tg_chat_id" in payload or "telegram_chat_id" in payload
                if "tg_chat_id" in payload:
                    candidate.telegram_chat_id = payload["tg_chat_id"]
                elif "telegram_chat_id" in payload:
                    candidate.telegram_chat_id = payload["telegram_chat_id"]

                # Preserve existing token unless cleared or replaced with a non-empty value.
                token_updated = False
                clear_token = payload.get("clear_tg_token")
                if clear_token is True:
                    candidate.telegram_token = ""
                    token_updated = True
                else:
                    raw_token = payload.get("tg_token", payload.get("telegram_token"))
                    if raw_token is not None:
                        if not isinstance(raw_token, str):
                            raise ConfigError("tg_token must be a string.")
                        if raw_token.strip():
                            candidate.telegram_token = raw_token.strip()
                            token_updated = True

                candidate.validate()

                if chat_id_supplied:
                    persisted_tg_chat_id = candidate.telegram_chat_id
                    tg_chat_id_from_env = False
                if token_updated:
                    persisted_tg_token = candidate.telegram_token
                    tg_token_from_env = False

                prev_camera_index = self._config.camera_index
                camera_changed = candidate.camera_index != prev_camera_index
                restart_monitor_armed: bool | None = None

                if camera_changed:
                    if self._enrolling:
                        # Hot-switch enrollment camera BEFORE saving config.json so an
                        # unreadable camera index never overwrites the working saved config.
                        self._enrollment_gen += 1
                        self._close_enrollment_grabber_locked()
                        self._reset_enrollment_state_locked()
                        try:
                            self._enrollment_grabber = self._open_enrollment_grabber_locked(
                                candidate.camera_index
                            )
                            self._last_error = ""
                        except ControllerError:
                            self._enrolling = False
                            notify_on_error = True
                            raise
                    elif self._engine is not None and self._engine.get_status().running:
                        restart_monitor_armed = (
                            self._engine.get_status().state != EngineState.DISARMED
                        )
                        # Stop active monitor before persisting so a 409 stop-timeout leaves
                        # self._config and config.json untouched.
                        self._stop_monitor_locked()
                        probe_cap: Any = None
                        try:
                            probe_cap = self._camera_factory(candidate.camera_index)
                        except Exception as exc:
                            err = f"Cannot open camera index {candidate.camera_index}: {exc}"
                            self._last_error = err
                            notify_on_error = True
                            raise ControllerError(err, status_code=503) from exc
                        if probe_cap is None or not probe_cap.isOpened():
                            if probe_cap is not None:
                                with contextlib.suppress(Exception):
                                    probe_cap.release()
                            err = (
                                f"Cannot open camera index {candidate.camera_index}. "
                                "Check OS camera permissions and ensure no other app is using it."
                            )
                            self._last_error = err
                            notify_on_error = True
                            raise ControllerError(err, status_code=503)
                        with contextlib.suppress(Exception):
                            probe_cap.release()

                disk_config = replace(
                    candidate,
                    telegram_token=persisted_tg_token,
                    telegram_chat_id=persisted_tg_chat_id,
                )
                save_config(disk_config, self._config_path)
                self._config = candidate
                self._persisted_tg_token = persisted_tg_token
                self._persisted_tg_chat_id = persisted_tg_chat_id
                self._tg_token_from_env = tg_token_from_env
                self._tg_chat_id_from_env = tg_chat_id_from_env
                self._snapshot_store = SnapshotStore(
                    directory=self._snapshots_dir,
                    max_snapshots=candidate.max_snapshots,
                )

                if restart_monitor_armed is not None:
                    self._engine = self._create_monitor_engine_locked()
                    self._engine.start(armed=restart_monitor_armed)
                elif not camera_changed and self._engine is not None:
                    self._engine.update_settings(
                        mode=candidate.mode,
                        tolerance=candidate.tolerance,
                        interval=candidate.interval,
                        owner_grace=candidate.owner_grace,
                        walk_away_seconds=candidate.walk_away_seconds,
                        streak_limit=candidate.streak_limit,
                        shoulder_surf_streak=candidate.shoulder_surf_streak,
                        lock_cooldown=candidate.lock_cooldown,
                    )
                    self._engine.update_snapshot_store(self._snapshot_store)
                    self._engine.update_notifier(self._make_notifier(candidate))
        except ControllerError:
            if notify_on_error:
                self._notify_status_change()
            raise

        event_msg = (
            f"Switched camera to index {candidate.camera_index}."
            if camera_changed
            else f"Settings saved (mode: {candidate.mode.value})."
        )
        self._record_event("config_updated", event_msg)
        self._notify_status_change()
        return self.get_public_config()

    def detect_telegram_chat(self, token_override: str | None = None) -> dict[str, Any]:
        """Auto-detect the user's Telegram chat ID without saving or leaking the token."""
        if token_override is not None and not isinstance(token_override, str):
            raise ConfigError("tg_token must be a string.")

        with self._op_lock:
            saved_token = self._config.telegram_token.strip()
            lang = resolve_language(self._config.language)

        cleaned_override = token_override.strip() if token_override else ""
        effective_token = cleaned_override if cleaned_override else saved_token

        if not effective_token:
            return {
                "ok": False,
                "status": "missing_token",
                "error_code": "missing_token",
                "message": translate("tg.err_missing_token", lang=lang),
            }

        if self._chat_discoverer is not None:
            return self._chat_discoverer(effective_token)
        return discover_telegram_chat(effective_token, language=lang, urlopen=self._urlopen)

    def send_telegram_test(
        self,
        *,
        token_override: str | None = None,
        chat_id_override: str | None = None,
    ) -> NotificationResult:
        """Send a test Telegram alert with optional unsaved overrides (never mutates config)."""
        if token_override is not None and not isinstance(token_override, str):
            raise ConfigError("tg_token must be a string.")
        if chat_id_override is not None and not isinstance(chat_id_override, str):
            raise ConfigError("tg_chat_id must be a string.")

        with self._op_lock:
            saved_token = self._config.telegram_token.strip()
            saved_chat_id = self._config.telegram_chat_id.strip()
            lang = resolve_language(self._config.language)

        effective_token = (
            token_override.strip() if (token_override and token_override.strip()) else saved_token
        )
        effective_chat_id = (
            chat_id_override.strip()
            if (chat_id_override and chat_id_override.strip())
            else saved_chat_id
        )
        notifier = TelegramNotifier(
            token=effective_token,
            chat_id=effective_chat_id,
            language=lang,
            urlopen=self._urlopen,
        )
        result = notifier.send_test_alert()
        if result.sent:
            self._record_event("telegram_test", "Telegram test alert sent successfully.")
        else:
            self._record_event("telegram_test_failed", f"Telegram test failed: {result.error}")
        return result

    # ------------------------------------------------------------------
    # Guided 3-Angle Enrollment (single-owner camera handoff)
    # ------------------------------------------------------------------

    def start_enrollment(self) -> dict[str, Any]:
        """Stop monitoring cleanly and open camera for guided 3-angle enrollment."""
        notify_on_error = False
        try:
            with self._camera_lock, self._op_lock:
                try:
                    self._recognizer.ensure_ready()
                except FaceEngineImportError as exc:
                    self._last_error = str(exc)
                    raise ControllerError(str(exc), status_code=500) from exc

                had_active = self._enrolling or (self._engine is not None)

                # Release monitor camera first so camera is NEVER double-opened.
                self._stop_monitor_locked()
                self._close_enrollment_grabber_locked()

                # Clear enrollment state right after stopping prior camera owners so a
                # failed camera open never wedges _enrolling=True or retains stale poses.
                self._enrolling = False
                self._enrollment_gen += 1
                self._reset_enrollment_state_locked()
                notify_on_error = had_active

                self._enrollment_grabber = self._open_enrollment_grabber_locked(
                    self._config.camera_index
                )
                self._enrolling = True
                self._last_error = ""
                snapshot = self._enrollment_snapshot_locked()
        except ControllerError:
            if notify_on_error:
                self._notify_status_change()
            raise

        self._record_event("enrollment_started", "Face scan started.")
        self._notify_status_change()
        return snapshot

    def capture_enrollment_angle(self, angle: str | None = None) -> dict[str, Any]:
        """Capture and strictly validate a single-face, landmark-verified pose sample."""
        with self._capture_lock:
            with self._op_lock:
                if not self._enrolling or self._enrollment_grabber is None:
                    raise ControllerError(
                        "Enrollment session is not active. Call /api/enrollment/start first.",
                        status_code=409,
                    )
                gen = self._enrollment_gen
                if angle is None:
                    resolved_angle = self._next_target_pose_locked()
                    if resolved_angle is None:
                        snap = self._enrollment_snapshot_locked()
                        return {
                            **snap,
                            "status": EnrollmentStatus.OK.value,
                            "accepted": False,
                            "angle": None,
                            "face_count": snap["live_face_count"] or 0,
                            "message": "All 3 poses already captured.",
                        }
                else:
                    if angle not in ENROLLMENT_POSES:
                        raise ControllerError(
                            f"Invalid angle {angle!r}; expected one of {ENROLLMENT_POSES}.",
                            status_code=400,
                        )
                    resolved_angle = angle

                ok, frame = self._enrollment_grabber.read()
                if not ok or frame is None:
                    snap = self._enrollment_snapshot_locked()
                    return {
                        **snap,
                        "status": "camera_error",
                        "accepted": False,
                        "angle": resolved_angle,
                        "target_pose": resolved_angle,
                        "face_count": 0,
                        "message": (
                            "Camera frame not available yet — please wait a moment and retry."
                        ),
                    }
                baseline_yaw = self._enrollment_baseline_yaw

            # Run full-resolution face detection, 68-point landmark head-yaw check,
            # and (only when pose matches) 128-d encoding outside _op_lock while
            # serialized under _capture_lock.
            rgb = np.ascontiguousarray(frame[:, :, 2::-1])
            locations = [
                tuple(int(v) for v in box)
                for box in self._recognizer.detect_locations_rgb(rgb)
            ]
            face_count = len(locations)

            if face_count == 0:
                with self._op_lock:
                    if not self._enrolling or self._enrollment_gen != gen:
                        raise ControllerError(
                            "Enrollment session changed; retry capture.",
                            status_code=409,
                        )
                    self._enrollment_live_face_count = 0
                    self._enrollment_live_yaw = None
                    self._enrollment_live_relative_yaw = None
                    self._enrollment_live_pose = None
                    snap = self._enrollment_snapshot_locked()
                return {
                    **snap,
                    "status": EnrollmentStatus.NO_FACE.value,
                    "accepted": False,
                    "angle": resolved_angle,
                    "target_pose": resolved_angle,
                    "face_count": 0,
                    "message": "No face detected. Turn slightly back — keep both eyes visible.",
                }

            if face_count > 1:
                with self._op_lock:
                    if not self._enrolling or self._enrollment_gen != gen:
                        raise ControllerError(
                            "Enrollment session changed; retry capture.",
                            status_code=409,
                        )
                    self._enrollment_live_face_count = face_count
                    self._enrollment_live_yaw = None
                    self._enrollment_live_relative_yaw = None
                    self._enrollment_live_pose = None
                    snap = self._enrollment_snapshot_locked()
                return {
                    **snap,
                    "status": EnrollmentStatus.MULTIPLE_FACES.value,
                    "accepted": False,
                    "angle": resolved_angle,
                    "target_pose": resolved_angle,
                    "face_count": face_count,
                    "message": (
                        f"Detected {face_count} faces — bystanders are rejected during enrollment. "
                        "Ensure only your face is visible."
                    ),
                }

            try:
                landmarks_list = self._recognizer.detect_landmarks_rgb(
                    rgb, face_locations=locations, model="large"
                )
            except Exception:
                landmarks_list = []

            yaw = estimate_head_yaw(landmarks_list[0], mirrored=False) if landmarks_list else None
            if yaw is None:
                with self._op_lock:
                    if not self._enrolling or self._enrollment_gen != gen:
                        raise ControllerError(
                            "Enrollment session changed; retry capture.",
                            status_code=409,
                        )
                    self._enrollment_live_face_count = 1
                    self._enrollment_live_yaw = None
                    self._enrollment_live_relative_yaw = None
                    self._enrollment_live_pose = None
                    snap = self._enrollment_snapshot_locked()
                return {
                    **snap,
                    "status": EnrollmentStatus.WRONG_POSE.value,
                    "accepted": False,
                    "angle": resolved_angle,
                    "target_pose": resolved_angle,
                    "live_pose": None,
                    "live_yaw": None,
                    "live_relative_yaw": None,
                    "face_count": 1,
                    "message": (
                        "Could not measure head pose — keep your face well-lit and centered."
                    ),
                }

            effective_baseline = 0.0 if baseline_yaw is None else baseline_yaw
            relative_yaw = yaw - effective_baseline
            if resolved_angle == "center":
                live_pose = classify_pose(
                    yaw,
                    baseline_yaw=None,
                    center_tolerance=ENROLLMENT_CENTER_CAPTURE_TOLERANCE,
                    turn_threshold=ENROLLMENT_TURN_THRESHOLD,
                )
                pose_matches = abs(yaw) <= ENROLLMENT_CENTER_CAPTURE_TOLERANCE
                wrong_pose_msg = "Look straight ahead at the camera."
            elif resolved_angle == "left":
                live_pose = classify_pose(
                    yaw,
                    baseline_yaw=effective_baseline,
                    center_tolerance=ENROLLMENT_CENTER_CAPTURE_TOLERANCE,
                    turn_threshold=ENROLLMENT_TURN_THRESHOLD,
                )
                pose_matches = relative_yaw <= -ENROLLMENT_TURN_THRESHOLD
                wrong_pose_msg = "Slowly turn slightly left."
            else:
                live_pose = classify_pose(
                    yaw,
                    baseline_yaw=effective_baseline,
                    center_tolerance=ENROLLMENT_CENTER_CAPTURE_TOLERANCE,
                    turn_threshold=ENROLLMENT_TURN_THRESHOLD,
                )
                pose_matches = relative_yaw >= ENROLLMENT_TURN_THRESHOLD
                wrong_pose_msg = "Slowly turn slightly right."

            if not pose_matches:
                with self._op_lock:
                    if not self._enrolling or self._enrollment_gen != gen:
                        raise ControllerError(
                            "Enrollment session changed; retry capture.",
                            status_code=409,
                        )
                    self._enrollment_live_face_count = 1
                    self._enrollment_live_yaw = yaw
                    self._enrollment_live_relative_yaw = relative_yaw
                    self._enrollment_live_pose = live_pose
                    snap = self._enrollment_snapshot_locked()
                return {
                    **snap,
                    "status": EnrollmentStatus.WRONG_POSE.value,
                    "accepted": False,
                    "angle": resolved_angle,
                    "target_pose": resolved_angle,
                    "live_pose": live_pose,
                    "live_yaw": round(yaw, 4),
                    "live_relative_yaw": round(relative_yaw, 4),
                    "face_count": 1,
                    "message": wrong_pose_msg,
                }

            encodings = self._recognizer.encode_faces_rgb(rgb, locations)
            vec: np.ndarray | None = None
            if len(encodings) == 1:
                candidate_vec = np.asarray(encodings[0], dtype=np.float64)
                if candidate_vec.shape == (ENCODING_DIM,) and bool(
                    np.all(np.isfinite(candidate_vec))
                ):
                    vec = candidate_vec

            with self._op_lock:
                if not self._enrolling or self._enrollment_gen != gen:
                    raise ControllerError(
                        "Enrollment session changed; retry capture.",
                        status_code=409,
                    )
                if vec is None:
                    self._enrollment_live_face_count = 1
                    self._enrollment_live_yaw = yaw
                    self._enrollment_live_relative_yaw = relative_yaw
                    self._enrollment_live_pose = live_pose
                    snap = self._enrollment_snapshot_locked()
                    return {
                        **snap,
                        "status": EnrollmentStatus.ENCODING_FAILED.value,
                        "accepted": False,
                        "angle": resolved_angle,
                        "target_pose": resolved_angle,
                        "face_count": 1,
                        "message": (
                            "Could not extract a clean face encoding — hold still and retry."
                        ),
                    }

                bucket = self._enrollment_pose_vectors[resolved_angle]
                if len(bucket) < ENROLLMENT_SAMPLES_PER_POSE:
                    bucket.append(vec)
                    if resolved_angle == "center":
                        self._enrollment_center_yaws.append(yaw)
                        self._enrollment_baseline_yaw = sum(self._enrollment_center_yaws) / len(
                            self._enrollment_center_yaws
                        )
                else:
                    bucket[-1] = vec
                    if resolved_angle == "center" and self._enrollment_center_yaws:
                        self._enrollment_center_yaws[-1] = yaw
                        self._enrollment_baseline_yaw = sum(self._enrollment_center_yaws) / len(
                            self._enrollment_center_yaws
                        )

                updated_baseline = (
                    0.0 if self._enrollment_baseline_yaw is None else self._enrollment_baseline_yaw
                )
                self._enrollment_live_face_count = 1
                self._enrollment_live_yaw = yaw
                self._enrollment_live_relative_yaw = yaw - updated_baseline
                self._enrollment_live_pose = classify_pose(
                    yaw,
                    baseline_yaw=self._enrollment_baseline_yaw,
                    center_tolerance=ENROLLMENT_CENTER_PREVIEW_TOLERANCE,
                    turn_threshold=ENROLLMENT_TURN_THRESHOLD,
                )
                snap = self._enrollment_snapshot_locked()
                return {
                    **snap,
                    "status": EnrollmentStatus.OK.value,
                    "accepted": True,
                    "angle": resolved_angle,
                    "face_count": 1,
                    "message": "Face captured.",
                }

    def complete_enrollment(self) -> dict[str, Any]:
        """Atomically save all 3-pose encodings to ``.npz`` and hot-reload immediately."""
        with self._op_lock:
            if not self._enrolling:
                raise ControllerError("No active enrollment session to complete.", status_code=409)
            missing_poses = [
                pose
                for pose in ENROLLMENT_POSES
                if len(self._enrollment_pose_vectors[pose]) < ENROLLMENT_SAMPLES_PER_POSE
            ]
            if missing_poses:
                raise ControllerError(
                    "Capture all 3 poses (center, left, right) before saving "
                    f"(remaining: {', '.join(missing_poses)}).",
                    status_code=400,
                )

            all_vectors: list[np.ndarray] = []
            for pose in ENROLLMENT_POSES:
                all_vectors.extend(self._enrollment_pose_vectors[pose])

            save_encodings(all_vectors, path=self._encodings_path)
            self._enrollment_gen += 1
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._reset_enrollment_state_locked()
            count = self._reload_encodings_locked()

        self._record_event(
            "enrollment_completed",
            f"Face profile saved ({count} encodings) — ready to arm.",
            encodings_count=count,
        )
        self._notify_status_change()
        return {
            "saved": True,
            "encodings_count": count,
            "status": self.get_status(),
        }

    def cancel_enrollment(self) -> dict[str, Any]:
        """Abort enrollment and release the camera cleanly."""
        with self._op_lock:
            self._enrollment_gen += 1
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._reset_enrollment_state_locked()
        self._record_event("enrollment_cancelled", "Face enrollment cancelled.")
        self._notify_status_change()
        return {"cancelled": True, "status": self.get_status()}

    def reset_enrollment(self) -> dict[str, Any]:
        """Disarm monitoring, cancel enrollment, and delete saved ``.npz`` encodings."""
        with self._op_lock:
            self._stop_monitor_locked()
            self._enrollment_gen += 1
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._reset_enrollment_state_locked()
            try:
                removed = delete_encodings(self._encodings_path)
            except (BiometricStorageError, OSError) as exc:
                raise ControllerError(
                    f"Failed to delete encodings: {exc}", status_code=500
                ) from exc
            self._known_encodings = None

        self._record_event("enrollment_reset", "Face profile deleted and guard disarmed.")
        self._notify_status_change()
        return {"deleted": removed, "status": self.get_status()}

    # ------------------------------------------------------------------
    # Intruder Snapshots (strict filename & path-traversal validation)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_valid_snapshot_filename(filename: Any) -> bool:
        if not isinstance(filename, str) or not filename:
            return False
        if "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename:
            return False
        return bool(SNAPSHOT_FILENAME_RE.fullmatch(filename))

    def _resolve_snapshot_path(self, filename: str) -> Path | None:
        """Strictly validate ``filename`` and resolve it inside ``snapshots_dir``."""
        if not self._is_valid_snapshot_filename(filename):
            return None

        candidate = self._snapshots_dir / filename
        if candidate.is_symlink():
            return None

        try:
            base_resolved = self._snapshots_dir.resolve()
            resolved = candidate.resolve()
        except OSError:
            return None

        if resolved.parent != base_resolved:
            return None
        return resolved

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List stored intruder snapshots newest-first."""
        if not self._snapshots_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for entry in self._snapshots_dir.iterdir():
            resolved = self._resolve_snapshot_path(entry.name)
            if resolved is None or not resolved.is_file():
                continue
            try:
                stat_res = resolved.stat()
            except OSError:
                continue
            items.append(
                {
                    "filename": entry.name,
                    "size": stat_res.st_size,
                    "mtime": stat_res.st_mtime,
                    "url": f"/api/snapshots/{entry.name}",
                }
            )
        items.sort(key=lambda item: item["filename"], reverse=True)
        return items

    def read_snapshot_bytes(self, filename: str) -> bytes:
        """Strictly validate ``filename`` against traversal/symlinks and return JPEG bytes."""
        if not self._is_valid_snapshot_filename(filename):
            raise ControllerError("Invalid snapshot filename.", status_code=400)

        resolved = self._resolve_snapshot_path(filename)
        if resolved is None or not resolved.is_file():
            raise ControllerError("Snapshot not found.", status_code=404)

        try:
            return resolved.read_bytes()
        except OSError as exc:
            raise ControllerError("Snapshot not found.", status_code=404) from exc

    def delete_snapshot(self, filename: str) -> dict[str, Any]:
        """Validate ``filename`` and delete a single stored intruder snapshot."""
        if not self._is_valid_snapshot_filename(filename):
            raise ControllerError("Invalid snapshot filename.", status_code=400)

        resolved = self._resolve_snapshot_path(filename)
        if resolved is None or not resolved.is_file():
            raise ControllerError("Snapshot not found.", status_code=404)

        try:
            resolved.unlink()
        except FileNotFoundError as exc:
            raise ControllerError("Snapshot not found.", status_code=404) from exc
        except OSError as exc:
            raise ControllerError(f"Failed to delete snapshot: {exc}", status_code=500) from exc

        remaining = len(self.list_snapshots())
        self._record_event("snapshot_deleted", f"Deleted intruder snapshot {filename}.")
        return {"ok": True, "deleted": filename, "remaining": remaining}

    def delete_snapshots(self, filenames: list[str]) -> dict[str, Any]:
        """Validate and bulk-delete up to ``MAX_BULK_DELETE_SNAPSHOTS`` snapshots."""
        if not isinstance(filenames, list) or len(filenames) == 0:
            raise ControllerError(
                "Field 'filenames' must be a non-empty list of valid snapshot names.",
                status_code=400,
            )
        if len(filenames) > MAX_BULK_DELETE_SNAPSHOTS:
            raise ControllerError(
                f"Cannot delete more than {MAX_BULK_DELETE_SNAPSHOTS} snapshots per request.",
                status_code=400,
            )

        unique_names: list[str] = []
        seen: set[str] = set()
        for name in filenames:
            if not self._is_valid_snapshot_filename(name):
                raise ControllerError("Invalid snapshot filename in list.", status_code=400)
            if name not in seen:
                seen.add(name)
                unique_names.append(name)

        deleted: list[str] = []
        for name in unique_names:
            resolved = self._resolve_snapshot_path(name)
            if resolved is None or not resolved.is_file():
                continue
            try:
                resolved.unlink()
                deleted.append(name)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise ControllerError(
                    f"Failed to delete snapshot {name}: {exc}", status_code=500
                ) from exc

        remaining = len(self.list_snapshots())
        if deleted:
            self._record_event(
                "snapshots_deleted",
                f"Deleted {len(deleted)} intruder snapshot(s).",
                deleted_count=len(deleted),
            )
        return {
            "ok": True,
            "deleted": deleted,
            "deleted_count": len(deleted),
            "remaining": remaining,
        }

    def clear_snapshots(self) -> int:
        """Delete all valid intruder snapshots in ``snapshots_dir``."""
        if not self._snapshots_dir.is_dir():
            return 0
        deleted = 0
        for entry in self._snapshots_dir.iterdir():
            resolved = self._resolve_snapshot_path(entry.name)
            if resolved is None or not resolved.is_file():
                continue
            try:
                resolved.unlink()
                deleted += 1
            except OSError:
                continue
        if deleted > 0:
            self._record_event("snapshots_cleared", f"Cleared {deleted} intruder snapshot(s).")
        return deleted

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Release all camera resources and stop background monitoring cleanly."""
        self._notify_stop.set()
        self._notify_event.set()
        with self._op_lock:
            self._enrollment_gen += 1
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._reset_enrollment_state_locked()
            self._stop_monitor_locked(force_clear=True)
        notify_thread = self._notify_thread
        if (
            notify_thread is not None
            and notify_thread.is_alive()
            and notify_thread is not threading.current_thread()
        ):
            notify_thread.join(timeout=2.0)
        self._notify_thread = None


__all__ = [
    "ENROLLMENT_ANGLES",
    "ENROLLMENT_POSES",
    "ENROLLMENT_SAMPLES_PER_POSE",
    "ENROLLMENT_TARGET_SAMPLES",
    "SNAPSHOT_FILENAME_RE",
    "ControllerError",
    "EnrollmentStatus",
    "FaceLockController",
    "mask_token",
]
