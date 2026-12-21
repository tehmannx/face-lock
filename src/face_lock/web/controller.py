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

from face_lock.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_ENCODINGS_PATH,
    DEFAULT_SNAPSHOTS_DIR,
    LEGACY_ENCODINGS_PATH,
    AppConfig,
    ConfigError,
    load_config,
    save_config,
)
from face_lock.enrollment import (
    EnrollmentStatus,
    validate_enrollment_frame,
)
from face_lock.lockers import ScreenLocker, UnsupportedPlatformError, get_screen_locker
from face_lock.monitor import (
    MonitorEngine,
    MonitorEvent,
    _default_camera_factory,
    _FrameGrabber,
)
from face_lock.notifier import NotificationResult, TelegramNotifier
from face_lock.recognizer import FaceEngineImportError, FaceRecognizer
from face_lock.snapshots import SnapshotStore
from face_lock.state_machine import EngineState, GuardMode
from face_lock.storage import (
    BiometricStorageError,
    EnrollmentNotFoundError,
    LegacyEnrollmentError,
    delete_encodings,
    has_legacy_encodings,
    load_encodings,
    save_encodings,
)

logger = logging.getLogger(__name__)

ENROLLMENT_ANGLES: tuple[str, ...] = ("front", "left", "right")
SAMPLES_PER_POSE: int = 2
ENROLLMENT_PREVIEW_MAX_WIDTH: int = 640
SNAPSHOT_FILENAME_RE = re.compile(r"^intruder_\d{8}_\d{6}_\d{6}\.jpg$")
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
) -> np.ndarray:
    """Draw live emerald/red face boxes on the mirrored enrollment preview frame."""
    try:
        import cv2
    except Exception:
        return mirrored_frame

    annotated = mirrored_frame.copy()
    inv_scale = 1.0 / scale if scale > 0 else 1.0
    face_count = len(locations)
    color = (129, 185, 16) if face_count == 1 else (68, 68, 239)

    for top, right, bottom, left in locations:
        t = int(top * inv_scale)
        r = int(right * inv_scale)
        b = int(bottom * inv_scale)
        lf = int(left * inv_scale)
        cv2.rectangle(annotated, (lf, t), (r, b), color, 2)
        if face_count == 1:
            cv2.putText(
                annotated,
                "Face ready",
                (lf, max(20, t - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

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
        clock: Callable[[], float] | None = None,
        on_status_change: Callable[[], None] | None = None,
        annotate_preview: bool = True,
    ) -> None:
        self._config_path = Path(config_path)
        self._encodings_path = Path(encodings_path)
        self._snapshots_dir = Path(snapshots_dir)
        self._recognizer = recognizer if recognizer is not None else FaceRecognizer()
        self._camera_factory = (
            _default_camera_factory if camera_factory is None else camera_factory
        )
        self._urlopen = urlopen
        self._clock = time.monotonic if clock is None else clock
        self._on_status_change = on_status_change
        self._annotate_preview = annotate_preview

        self._config: AppConfig = load_config(self._config_path)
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

        # Locks: _op_lock serializes lifecycle mutations (arm/disarm/enroll/config);
        # _events_lock is strictly leaf-level so monitor callbacks never deadlock.
        self._op_lock = threading.RLock()
        self._events_lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_HISTORY_LIMIT)

        self._known_encodings: np.ndarray | None = None
        self._engine: MonitorEngine | None = None
        self._last_error: str = self._locker_error
        self._last_lock_reason: str | None = None
        self._last_lock_time: float | None = None

        # Guided 3-angle enrollment state (mutually exclusive with MonitorEngine).
        self._enrolling: bool = False
        self._enrollment_grabber: _FrameGrabber | None = None
        self._enrollment_samples: dict[str, list[np.ndarray]] = {
            angle: [] for angle in ENROLLMENT_ANGLES
        }
        self._enrollment_live_face_count: int | None = None

        self._reload_encodings_locked()
        self._record_event("ready", "FaceLock dashboard initialized.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _notify_status_change(self) -> None:
        cb = self._on_status_change
        if cb is None:
            return
        try:
            cb()
        except Exception:
            logger.exception("Status change callback failed.")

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
            urlopen=self._urlopen,
        )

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

    def _stop_monitor_locked(self) -> None:
        engine = self._engine
        if engine is None:
            return
        status = engine.get_status()
        if status.last_lock_reason is not None:
            self._last_lock_reason = status.last_lock_reason
        if status.last_lock_time is not None:
            self._last_lock_time = status.last_lock_time
        engine.stop(timeout=5.0)
        self._engine = None

    def _close_enrollment_grabber_locked(self) -> None:
        grabber = self._enrollment_grabber
        self._enrollment_grabber = None
        self._enrollment_live_face_count = None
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
            annotate_preview=self._annotate_preview,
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
            captured_angles = [
                angle
                for angle in ENROLLMENT_ANGLES
                if len(self._enrollment_samples.get(angle, ())) > 0
            ]
            completed_angles = [
                angle
                for angle in ENROLLMENT_ANGLES
                if len(self._enrollment_samples.get(angle, ())) >= SAMPLES_PER_POSE
            ]
            pose_counts = {
                angle: len(self._enrollment_samples.get(angle, ()))
                for angle in ENROLLMENT_ANGLES
            }
            total_captured = sum(pose_counts.values())
            live_faces = self._enrollment_live_face_count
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
            "tg_configured": bool(cfg.telegram_token and cfg.telegram_chat_id),
            "tg_token_masked": mask_token(cfg.telegram_token),
            "tg_chat_id": cfg.telegram_chat_id,
            "enrollment": {
                "active": enrolling,
                "captured_angles": captured_angles,
                "completed_angles": completed_angles,
                "pose_counts": pose_counts,
                "samples_per_pose": SAMPLES_PER_POSE,
                "total_captured": total_captured,
                "total_required": len(ENROLLMENT_ANGLES) * SAMPLES_PER_POSE,
                "total_angles": len(ENROLLMENT_ANGLES),
                "live_face_count": live_faces,
            },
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
                engine: MonitorEngine | None = None
            else:
                enrolling_frame = None
                engine = self._engine

        if enrolling_frame is not None:
            # Mirror horizontally so left/right head turns feel natural, then run
            # live face detection (scaled only if width > 640) and JPEG encoding
            # outside _op_lock so slow webcam frames never starve other API calls.
            try:
                import cv2

                mirrored = cv2.flip(enrolling_frame, 1)
            except Exception:
                mirrored = enrolling_frame[:, ::-1, :].copy()

            detected_locs: list[tuple[int, int, int, int]] = []
            detected_count: int | None = None
            scale = 1.0
            try:
                small, scale = _downscale_for_preview(
                    mirrored, max_width=ENROLLMENT_PREVIEW_MAX_WIDTH
                )
                rgb = np.ascontiguousarray(small[:, :, 2::-1])
                detected_locs = self._recognizer.detect_locations_rgb(rgb)
                detected_count = len(detected_locs)
            except Exception:
                pass

            if detected_count is not None:
                with self._op_lock:
                    if self._enrolling:
                        self._enrollment_live_face_count = detected_count

            annotated = _annotate_enrollment_preview(mirrored, detected_locs, scale)
            return _encode_jpeg(annotated, quality=80)

        if engine is None:
            return None

        return engine.get_latest_jpeg(quality=80)

    # ------------------------------------------------------------------
    # Arm / Disarm / Mode
    # ------------------------------------------------------------------

    def arm(self) -> dict[str, Any]:
        """Start monitoring and arm protection (requires enrolled face encodings)."""
        with self._op_lock:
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
            "tg_configured": bool(cfg.telegram_token and cfg.telegram_chat_id),
            "tg_token_set": bool(cfg.telegram_token),
            "tg_token_masked": mask_token(cfg.telegram_token),
            "tg_chat_id": cfg.telegram_chat_id,
        }

    def update_config(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate via ``AppConfig.validate()``, persist atomically, and apply live."""
        if not isinstance(payload, Mapping):
            raise ConfigError("Configuration payload must be a JSON object.")

        with self._op_lock:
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

            if "tg_chat_id" in payload:
                candidate.telegram_chat_id = payload["tg_chat_id"]
            elif "telegram_chat_id" in payload:
                candidate.telegram_chat_id = payload["telegram_chat_id"]

            # Preserve existing token unless explicitly cleared or replaced with non-empty value.
            clear_token = payload.get("clear_tg_token")
            if clear_token is True:
                candidate.telegram_token = ""
            else:
                raw_token = payload.get("tg_token", payload.get("telegram_token"))
                if raw_token is not None:
                    if not isinstance(raw_token, str):
                        raise ConfigError("tg_token must be a string.")
                    if raw_token.strip():
                        candidate.telegram_token = raw_token.strip()

            candidate.validate()
            save_config(candidate, self._config_path)
            self._config = candidate
            self._snapshot_store = SnapshotStore(
                directory=self._snapshots_dir,
                max_snapshots=candidate.max_snapshots,
            )

            if self._engine is not None:
                self._engine.update_settings(
                    mode=candidate.mode,
                    tolerance=candidate.tolerance,
                    owner_grace=candidate.owner_grace,
                    walk_away_seconds=candidate.walk_away_seconds,
                    streak_limit=candidate.streak_limit,
                    shoulder_surf_streak=candidate.shoulder_surf_streak,
                    lock_cooldown=candidate.lock_cooldown,
                )
                self._engine.update_notifier(self._make_notifier(candidate))

        self._record_event("config_updated", f"Settings saved (mode: {candidate.mode.value}).")
        self._notify_status_change()
        return self.get_public_config()

    def send_telegram_test(self) -> NotificationResult:
        """Send a test Telegram alert using saved credentials (redacted result)."""
        with self._op_lock:
            notifier = self._make_notifier()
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
        with self._op_lock:
            try:
                self._recognizer.ensure_ready()
            except FaceEngineImportError as exc:
                self._last_error = str(exc)
                raise ControllerError(str(exc), status_code=500) from exc

            # Release monitor camera first so camera 0 is NEVER double-opened.
            self._stop_monitor_locked()
            self._close_enrollment_grabber_locked()

            try:
                cap = self._camera_factory(self._config.camera_index)
            except Exception as exc:
                err = f"Cannot open camera index {self._config.camera_index}: {exc}"
                self._last_error = err
                raise ControllerError(err, status_code=503) from exc

            if cap is None or not cap.isOpened():
                if cap is not None:
                    with contextlib.suppress(Exception):
                        cap.release()
                err = (
                    f"Cannot open camera index {self._config.camera_index}. "
                    "Check OS camera permissions and ensure no other app is using it."
                )
                self._last_error = err
                raise ControllerError(err, status_code=503)

            grabber = _FrameGrabber(cap)
            grabber.wait_ready(timeout=1.5)
            self._enrollment_grabber = grabber
            self._enrollment_samples = {angle: [] for angle in ENROLLMENT_ANGLES}
            self._enrollment_live_face_count = None
            self._enrolling = True
            self._last_error = ""

        self._record_event("enrollment_started", "Face enrollment started.")
        self._notify_status_change()
        return {
            "active": True,
            "angles": list(ENROLLMENT_ANGLES),
            "samples_per_pose": SAMPLES_PER_POSE,
            "total_required": len(ENROLLMENT_ANGLES) * SAMPLES_PER_POSE,
            "captured_angles": [],
            "completed_angles": [],
        }

    def capture_enrollment_angle(self, angle: str) -> dict[str, Any]:
        """Capture and strictly validate a single-face frame for ``front|left|right``."""
        if angle not in ENROLLMENT_ANGLES:
            raise ControllerError(
                f"Invalid angle {angle!r}; expected one of {ENROLLMENT_ANGLES}.",
                status_code=400,
            )

        with self._op_lock:
            if not self._enrolling or self._enrollment_grabber is None:
                raise ControllerError(
                    "Enrollment session is not active. Call /api/enrollment/start first.",
                    status_code=409,
                )
            ok, frame = self._enrollment_grabber.read()
            if not ok or frame is None:
                pose_counts = {a: len(self._enrollment_samples[a]) for a in ENROLLMENT_ANGLES}
                captured = [a for a in ENROLLMENT_ANGLES if pose_counts[a] > 0]
                completed = [a for a in ENROLLMENT_ANGLES if pose_counts[a] >= SAMPLES_PER_POSE]
                return {
                    "status": "camera_error",
                    "accepted": False,
                    "angle": angle,
                    "face_count": 0,
                    "message": "Camera frame not available yet — please wait a moment and retry.",
                    "pose_samples": pose_counts[angle],
                    "samples_per_pose": SAMPLES_PER_POSE,
                    "total_captured": sum(pose_counts.values()),
                    "total_required": len(ENROLLMENT_ANGLES) * SAMPLES_PER_POSE,
                    "captured_angles": captured,
                    "completed_angles": completed,
                    "all_captured": len(completed) == len(ENROLLMENT_ANGLES),
                }

        # Run full-resolution single-face validation & encoding outside _op_lock.
        result = validate_enrollment_frame(frame, detector=self._recognizer)

        with self._op_lock:
            if not self._enrolling:
                raise ControllerError(
                    "Enrollment session ended before capture completed.",
                    status_code=409,
                )
            self._enrollment_live_face_count = result.face_count
            if result.accepted and result.encoding is not None:
                bucket = self._enrollment_samples[angle]
                if len(bucket) < SAMPLES_PER_POSE:
                    bucket.append(result.encoding)
                else:
                    bucket[-1] = result.encoding

            pose_counts = {a: len(self._enrollment_samples[a]) for a in ENROLLMENT_ANGLES}
            captured = [a for a in ENROLLMENT_ANGLES if pose_counts[a] > 0]
            completed = [a for a in ENROLLMENT_ANGLES if pose_counts[a] >= SAMPLES_PER_POSE]
            return {
                "status": result.status.value,
                "accepted": result.accepted,
                "angle": angle,
                "face_count": result.face_count,
                "message": result.message,
                "pose_samples": pose_counts[angle],
                "samples_per_pose": SAMPLES_PER_POSE,
                "total_captured": sum(pose_counts.values()),
                "total_required": len(ENROLLMENT_ANGLES) * SAMPLES_PER_POSE,
                "captured_angles": captured,
                "completed_angles": completed,
                "all_captured": len(completed) == len(ENROLLMENT_ANGLES),
            }

    def complete_enrollment(self) -> dict[str, Any]:
        """Atomically save captured encodings to ``.npz`` and hot-reload immediately."""
        with self._op_lock:
            if not self._enrolling:
                raise ControllerError("No active enrollment session to complete.", status_code=409)
            captured_vecs = [
                vec
                for angle in ENROLLMENT_ANGLES
                for vec in self._enrollment_samples[angle]
            ]
            if not captured_vecs:
                raise ControllerError(
                    "Capture at least one valid face angle before saving.",
                    status_code=400,
                )

            save_encodings(captured_vecs, path=self._encodings_path)
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._enrollment_samples = {angle: [] for angle in ENROLLMENT_ANGLES}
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
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._enrollment_samples = {angle: [] for angle in ENROLLMENT_ANGLES}
        self._record_event("enrollment_cancelled", "Face enrollment cancelled.")
        self._notify_status_change()
        return {"cancelled": True, "status": self.get_status()}

    def reset_enrollment(self) -> dict[str, Any]:
        """Disarm monitoring, cancel enrollment, and delete saved ``.npz`` encodings."""
        with self._op_lock:
            self._stop_monitor_locked()
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._enrollment_samples = {angle: [] for angle in ENROLLMENT_ANGLES}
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

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List stored intruder snapshots newest-first."""
        if not self._snapshots_dir.is_dir():
            return []
        base_resolved = self._snapshots_dir.resolve()
        items: list[dict[str, Any]] = []
        for entry in self._snapshots_dir.iterdir():
            if not SNAPSHOT_FILENAME_RE.match(entry.name):
                continue
            if entry.is_symlink() or not entry.is_file():
                continue
            try:
                resolved = entry.resolve()
                if not resolved.is_relative_to(base_resolved):
                    continue
                stat_res = entry.stat()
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
        if not SNAPSHOT_FILENAME_RE.match(filename):
            raise ControllerError("Invalid snapshot filename.", status_code=400)

        candidate = self._snapshots_dir / filename
        if candidate.is_symlink():
            raise ControllerError("Snapshot not found.", status_code=404)
        if not candidate.is_file():
            raise ControllerError("Snapshot not found.", status_code=404)

        try:
            base_resolved = self._snapshots_dir.resolve()
            resolved = candidate.resolve()
        except OSError as exc:
            raise ControllerError("Snapshot not found.", status_code=404) from exc

        if not resolved.is_relative_to(base_resolved):
            raise ControllerError("Invalid snapshot path.", status_code=400)

        try:
            return resolved.read_bytes()
        except OSError as exc:
            raise ControllerError("Snapshot not found.", status_code=404) from exc

    def clear_snapshots(self) -> int:
        """Delete all valid intruder snapshots in ``snapshots_dir``."""
        if not self._snapshots_dir.is_dir():
            return 0
        base_resolved = self._snapshots_dir.resolve()
        deleted = 0
        for entry in self._snapshots_dir.iterdir():
            if not SNAPSHOT_FILENAME_RE.match(entry.name):
                continue
            if entry.is_symlink() or not entry.is_file():
                continue
            try:
                resolved = entry.resolve()
                if not resolved.is_relative_to(base_resolved):
                    continue
                entry.unlink()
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
        with self._op_lock:
            self._close_enrollment_grabber_locked()
            self._enrolling = False
            self._stop_monitor_locked()


__all__ = [
    "ENROLLMENT_ANGLES",
    "SNAPSHOT_FILENAME_RE",
    "ControllerError",
    "EnrollmentStatus",
    "FaceLockController",
    "mask_token",
]
