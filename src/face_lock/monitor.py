"""Thread-safe monitoring engine, background frame grabber, and clean post-lock resume."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from face_lock.camera import open_camera
from face_lock.config import AppConfig, ConfigError
from face_lock.i18n import resolve_language
from face_lock.lockers import LockResult, ScreenLocker, get_screen_locker
from face_lock.lockers.macos import MacOSScreenLocker
from face_lock.notifier import TelegramNotifier, redact_token
from face_lock.recognizer import AnalysisResult, FaceRecognizer
from face_lock.snapshots import SnapshotStore
from face_lock.state_machine import (
    EngineState,
    FrameObservation,
    GuardMode,
    GuardStateMachine,
    LockAction,
    StateTransition,
)
from face_lock.storage import validate_encodings_array

logger = logging.getLogger(__name__)

PREVIEW_WIDTH: int = 320
MAX_CONCURRENT_ALERTS: int = 4


class _FrameGrabber:
    """Drains the camera buffer on a background thread so ``cap.read()`` lag never
    delays recognition — the monitor loop always processes the freshest frame.

    The grabber thread owns ``cap`` and releases it in its ``finally`` block.
    Consecutive failed reads clear the cached frame so an unplugged or stalled
    camera fails safe into ``CAMERA_ERROR`` instead of replaying a stale frame.
    """

    def __init__(self, cap: Any, *, stale_failure_threshold: int = 5) -> None:
        self._cap = cap
        self._frame: np.ndarray | None = None
        self._resolution: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._running = True
        self._stale_failure_threshold = max(1, stale_failure_threshold)
        self._consecutive_failures = 0
        self._ready_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="face-lock-frame-grabber",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            while self._running:
                try:
                    ret, frame = self._cap.read()
                except Exception:
                    ret, frame = False, None

                if ret and frame is not None:
                    res: tuple[int, int] | None = None
                    if hasattr(frame, "shape") and len(frame.shape) >= 2:
                        h, w = int(frame.shape[0]), int(frame.shape[1])
                        if w > 0 and h > 0:
                            res = (w, h)
                    with self._lock:
                        self._consecutive_failures = 0
                        self._frame = frame
                        if res is not None:
                            self._resolution = res
                    self._ready_event.set()
                else:
                    with self._lock:
                        self._consecutive_failures += 1
                        if self._consecutive_failures >= self._stale_failure_threshold:
                            self._frame = None
                    self._ready_event.set()
                    time.sleep(0.01)
        finally:
            self._ready_event.set()
            with contextlib.suppress(Exception):
                self._cap.release()

    def wait_ready(self, timeout: float = 1.0) -> bool:
        """Wait until at least one ``cap.read()`` attempt has completed."""
        return self._ready_event.wait(timeout=timeout)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def get_resolution(self) -> tuple[int, int] | None:
        with self._lock:
            return self._resolution

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=3.0)


@dataclass(frozen=True)
class MonitorEvent:
    """Structured event emitted by ``MonitorEngine`` for CLI logging or Milestone 3 UI."""

    kind: str
    message: str
    timestamp: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MonitorStatus:
    """Thread-safe point-in-time snapshot of ``MonitorEngine`` state."""

    running: bool
    state: EngineState
    mode: GuardMode
    paused_for_lock: bool
    unknown_streak: int
    streak_limit: int
    camera_error_count: int
    last_lock_reason: str | None
    last_lock_time: float | None
    last_snapshot_path: Path | None
    encodings_count: int
    tolerance: float
    owner_grace: float
    walk_away_seconds: float
    last_error: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "state": self.state.value,
            "mode": self.mode.value,
            "paused_for_lock": self.paused_for_lock,
            "unknown_streak": self.unknown_streak,
            "streak_limit": self.streak_limit,
            "camera_error_count": self.camera_error_count,
            "last_lock_reason": self.last_lock_reason,
            "last_lock_time": self.last_lock_time,
            "last_snapshot_path": str(self.last_snapshot_path) if self.last_snapshot_path else None,
            "encodings_count": self.encodings_count,
            "tolerance": self.tolerance,
            "owner_grace": self.owner_grace,
            "walk_away_seconds": self.walk_away_seconds,
            "last_error": self.last_error,
        }


EventCallback = Callable[[MonitorEvent], None]
UnlockWaiter = Callable[[threading.Event], bool]


def _default_camera_factory(camera_index: int) -> Any:
    return open_camera(camera_index)


def _draw_preview_overlay(
    frame: np.ndarray,
    analysis: AnalysisResult | None,
    transition: StateTransition,
    mode: GuardMode,
    streak_limit: int,
) -> np.ndarray:
    """Annotate a copy of ``frame`` with detection boxes and bottom status bar."""
    try:
        import cv2
    except Exception:
        return frame

    annotated = frame.copy()
    if analysis is not None:
        for det in analysis.detections:
            top, right, bottom, left = det.location
            color = (0, 220, 90) if det.is_known else (0, 60, 255)
            label = "You" if det.is_known else f"UNKNOWN ({det.min_distance:.2f})"
            cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
            cv2.putText(
                annotated,
                label,
                (left, max(18, top - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

    if transition.state == EngineState.DISARMED:
        status_text = f"[{mode.value}] DISARMED"
        status_color = (180, 180, 180)
        bar_streak = 0
        bar_limit = 1
    elif transition.state == EngineState.CAMERA_ERROR:
        status_text = "CAMERA ERROR"
        status_color = (0, 60, 255)
        bar_streak = 1
        bar_limit = 1
    elif analysis is None or analysis.face_count == 0:
        if mode == GuardMode.WALK_AWAY:
            status_text = f"[{mode.value}] Absent {transition.absence_seconds:.0f}s"
        else:
            status_text = f"[{mode.value}] No face"
        status_color = (180, 180, 180)
        bar_streak = 0
        bar_limit = 1
    else:
        status_text = f"[{mode.value}] Streak: {transition.unknown_streak}/{streak_limit}"
        status_color = (0, 60, 255) if transition.unknown_streak > 0 else (0, 220, 90)
        bar_streak = transition.unknown_streak
        bar_limit = max(1, streak_limit)

    h, w = annotated.shape[:2]
    bar_h = 36
    cv2.rectangle(annotated, (0, max(0, h - bar_h)), (w, h), (30, 30, 30), -1)
    cv2.putText(
        annotated,
        status_text,
        (10, max(16, h - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        2,
    )
    cv2.putText(
        annotated,
        "Q = quit",
        (max(10, w - 100), max(16, h - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (160, 160, 160),
        1,
    )
    if bar_limit > 0 and bar_streak > 0:
        bar_w = int(max(0, w - 20) * min(bar_streak / bar_limit, 1.0))
        cv2.rectangle(
            annotated,
            (10, max(0, h - bar_h - 6)),
            (10 + bar_w, max(0, h - bar_h - 2)),
            status_color,
            -1,
        )
    return annotated


class MonitorEngine:
    """Thread-safe controller for continuous webcam monitoring without ``os.execv``.

    Designed so both the CLI (``face-lock`` / ``faceguard.py``) and Milestone 3's
    local web UI + system tray control the exact same engine instance across lock
    and unlock cycles.
    """

    def __init__(
        self,
        known_encodings: np.ndarray,
        config: AppConfig | None = None,
        *,
        recognizer: FaceRecognizer | None = None,
        locker: ScreenLocker | None = None,
        snapshot_store: SnapshotStore | None = None,
        notifier: TelegramNotifier | None = None,
        on_event: EventCallback | None = None,
        clock: Callable[[], float] | None = None,
        camera_factory: Callable[[int], Any] | None = None,
        unlock_waiter: UnlockWaiter | None = None,
        annotate_preview: bool = True,
        unlock_initial_delay: float = 3.0,
        unlock_poll_interval: float = 2.0,
        camera_retry_backoff: float = 1.0,
    ) -> None:
        self._known_encodings = validate_encodings_array(known_encodings)
        self._config = replace(config) if config is not None else AppConfig()
        self._config.validate()

        self._recognizer = recognizer if recognizer is not None else FaceRecognizer()
        self._locker = locker if locker is not None else get_screen_locker()
        self._snapshot_store = (
            snapshot_store
            if snapshot_store is not None
            else SnapshotStore(max_snapshots=self._config.max_snapshots)
        )
        self._notifier = (
            notifier
            if notifier is not None
            else TelegramNotifier(
                token=self._config.telegram_token,
                chat_id=self._config.telegram_chat_id,
                language=resolve_language(self._config.language),
            )
        )
        self._on_event = on_event
        self._clock = time.monotonic if clock is None else clock
        self._camera_factory = (
            _default_camera_factory if camera_factory is None else camera_factory
        )
        self._unlock_waiter = unlock_waiter
        self._annotate_preview = annotate_preview
        self._unlock_initial_delay = unlock_initial_delay
        self._unlock_poll_interval = unlock_poll_interval
        self._camera_retry_backoff = max(0.01, camera_retry_backoff)

        self._lock = threading.RLock()
        self._lock_depth = 0
        self._pending_events: list[MonitorEvent] = []
        self._alert_slots = threading.BoundedSemaphore(MAX_CONCURRENT_ALERTS)
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._paused_for_lock = False
        self._latest_frame: np.ndarray | None = None
        self._latest_detections: tuple[tuple[tuple[int, int, int, int], bool], ...] = ()
        self._last_lock_reason: str | None = None
        self._last_snapshot_path: Path | None = None
        self._last_error: str = ""
        self._last_grace_log: float = -1.0

        self._sm = GuardStateMachine(
            self._config.to_state_machine_config(),
            on_state_change=self._handle_state_change,
            on_camera_error=self._handle_camera_error_callback,
        )

    @contextlib.contextmanager
    def _locked_state(self) -> Iterator[None]:
        """Acquire ``self._lock`` and flush any state-machine events strictly AFTER release."""
        pending: list[MonitorEvent] = []
        with self._lock:
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0 and self._pending_events:
                    pending = self._pending_events
                    self._pending_events = []
        if pending:
            self._dispatch_events(pending)

    def _dispatch_event(self, event: MonitorEvent) -> None:
        cb = self._on_event
        if cb is None:
            return
        try:
            cb(event)
        except Exception:
            logger.exception("Monitor event callback failed for event %s", event.kind)

    def _dispatch_events(self, events: list[MonitorEvent]) -> None:
        for event in events:
            self._dispatch_event(event)

    def _queue_event_locked(self, kind: str, message: str, **details: Any) -> None:
        """Buffer an event while holding ``self._lock``; dispatched only after lock release."""
        if self._on_event is None:
            return
        self._pending_events.append(
            MonitorEvent(
                kind=kind,
                message=message,
                timestamp=self._clock(),
                details=details,
            )
        )

    def _emit(self, kind: str, message: str, **details: Any) -> None:
        if self._on_event is None:
            return
        event = MonitorEvent(
            kind=kind,
            message=message,
            timestamp=self._clock(),
            details=details,
        )
        self._dispatch_event(event)

    def _handle_state_change(
        self, old_state: EngineState, new_state: EngineState, reason: str
    ) -> None:
        if old_state == EngineState.CAMERA_ERROR and new_state == EngineState.ARMED:
            self._last_error = ""
        self._queue_event_locked(
            "state_changed",
            f"State changed: {old_state.value} -> {new_state.value} ({reason})",
            old_state=old_state.value,
            new_state=new_state.value,
            reason=reason,
        )

    def _handle_camera_error_callback(self, error_count: int, error: str) -> None:
        self._last_error = error
        self._queue_event_locked(
            "camera_error",
            f"Camera failure threshold reached ({error_count}): {error}",
            error_count=error_count,
            error=error,
        )

    def start(self, *, armed: bool = True) -> None:
        """Start the monitoring background thread with a fresh per-run ``stop_event``."""
        with self._locked_state():
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError(
                    "Previous MonitorEngine worker thread is still alive; "
                    "cannot start a concurrent monitor."
                )
            if self._running:
                raise RuntimeError("MonitorEngine is already running.")

            stop_event = threading.Event()
            self._stop_event = stop_event
            self._paused_for_lock = False
            self._last_error = ""
            if armed:
                self._sm.arm(self._clock())
            else:
                self._sm.disarm(self._clock())
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(stop_event,),
                name="face-lock-monitor",
                daemon=True,
            )
            self._thread.start()
        self._emit("started", "MonitorEngine started.", armed=armed)

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the monitoring loop to stop and wait cleanly for camera release.

        If the worker thread is still alive after ``timeout`` (e.g., blocked in
        network or OS subprocess I/O), the thread reference is retained so a
        subsequent ``start()`` refuses to launch a second concurrent worker.
        """
        with self._lock:
            thread = self._thread
            stop_event = self._stop_event
            if stop_event is not None:
                stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

        still_alive = thread is not None and thread.is_alive()
        with self._lock:
            if not still_alive:
                self._running = False
                self._paused_for_lock = False
                self._thread = None
                self._stop_event = None
                self._latest_frame = None
                self._latest_detections = ()

        if still_alive:
            logger.warning("MonitorEngine worker thread did not exit within %.1fs.", timeout)
            self._emit(
                "stop_timeout",
                f"MonitorEngine worker thread did not exit within {timeout:.1f}s.",
                timeout=timeout,
            )
        else:
            self._emit("stopped", "MonitorEngine stopped.")

    def arm(self) -> None:
        """Arm the guard state machine."""
        with self._locked_state():
            self._sm.arm(self._clock())
        self._emit("armed", "Guard armed.")

    def disarm(self) -> None:
        """Disarm the guard state machine (pauses locking while keeping engine alive)."""
        with self._locked_state():
            self._sm.disarm(self._clock())
        self._emit("disarmed", "Guard disarmed.")

    def set_mode(self, mode: GuardMode) -> None:
        """Change operating guard mode atomically and thread-safely."""
        if not isinstance(mode, GuardMode):
            raise ConfigError(f"mode must be a GuardMode, got {mode!r}")
        with self._locked_state():
            candidate = replace(self._config, mode=mode)
            self._sm.set_mode(candidate.mode, self._clock())
            self._config = candidate
        self._emit("mode_changed", f"Guard mode changed to {mode.value}.", mode=mode.value)

    def update_settings(
        self,
        *,
        tolerance: float | None = None,
        interval: float | None = None,
        owner_grace: float | None = None,
        walk_away_seconds: float | None = None,
        streak_limit: int | None = None,
        shoulder_surf_streak: int | None = None,
        lock_cooldown: float | None = None,
        mode: GuardMode | None = None,
    ) -> None:
        """Atomically validate and apply runtime sensitivity/mode parameters."""
        with self._locked_state():
            updates: dict[str, Any] = {}
            if tolerance is not None:
                updates["tolerance"] = tolerance
            if interval is not None:
                updates["interval"] = interval
            if owner_grace is not None:
                updates["owner_grace"] = owner_grace
            if walk_away_seconds is not None:
                updates["walk_away_seconds"] = walk_away_seconds
            if streak_limit is not None:
                updates["streak_limit"] = streak_limit
            if shoulder_surf_streak is not None:
                updates["shoulder_surf_streak"] = shoulder_surf_streak
            if lock_cooldown is not None:
                updates["lock_cooldown"] = lock_cooldown
            if mode is not None:
                if not isinstance(mode, GuardMode):
                    raise ConfigError(f"mode must be a GuardMode, got {mode!r}")
                updates["mode"] = mode

            if not updates:
                return

            # Validate candidate BEFORE swapping live config or state machine.
            candidate = replace(self._config, **updates)
            sm_config = candidate.to_state_machine_config()
            self._sm.update_config(sm_config, self._clock())
            self._config = candidate

    def update_encodings(self, known_encodings: np.ndarray) -> None:
        """Atomically replace known owner face encodings (e.g., after UI re-enrollment)."""
        validated = validate_encodings_array(known_encodings)
        with self._lock:
            self._known_encodings = validated
        self._emit(
            "encodings_updated",
            f"Loaded {int(validated.shape[0])} face encodings.",
            encodings_count=int(validated.shape[0]),
        )

    def update_snapshot_store(self, snapshot_store: SnapshotStore) -> None:
        """Atomically replace the active snapshot store (e.g., updated ``max_snapshots``)."""
        if not isinstance(snapshot_store, SnapshotStore):
            raise TypeError(
                f"snapshot_store must be a SnapshotStore, got {type(snapshot_store).__name__}"
            )
        with self._lock:
            self._snapshot_store = snapshot_store

    def update_notifier(self, notifier: TelegramNotifier) -> None:
        """Atomically replace the active Telegram notifier."""
        with self._lock:
            self._notifier = notifier

    def get_status(self) -> MonitorStatus:
        """Return an immutable snapshot of current engine status."""
        with self._lock:
            active_streak_limit = (
                self._config.shoulder_surf_streak
                if self._sm.mode == GuardMode.SHOULDER_SURF
                else self._config.streak_limit
            )
            return MonitorStatus(
                running=self._running,
                state=self._sm.state,
                mode=self._sm.mode,
                paused_for_lock=self._paused_for_lock,
                unknown_streak=self._sm.unknown_streak,
                streak_limit=active_streak_limit,
                camera_error_count=self._sm.camera_error_count,
                last_lock_reason=self._last_lock_reason,
                last_lock_time=self._sm.last_lock_time,
                last_snapshot_path=self._last_snapshot_path,
                encodings_count=int(self._known_encodings.shape[0]),
                tolerance=self._config.tolerance,
                owner_grace=self._config.owner_grace,
                walk_away_seconds=self._config.walk_away_seconds,
                last_error=self._last_error,
            )

    def get_latest_frame(self) -> np.ndarray | None:
        """Return a copy of the latest preview BGR frame (or None if unavailable)."""
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def get_latest_frame_and_detections(
        self,
    ) -> tuple[np.ndarray | None, tuple[tuple[tuple[int, int, int, int], bool], ...]]:
        """Return a copy of the latest frame and cached ``(box, is_known)`` pairs."""
        with self._lock:
            if self._latest_frame is None:
                return None, ()
            return self._latest_frame.copy(), self._latest_detections

    def get_active_camera_info(self) -> tuple[int, tuple[int, int] | None] | None:
        """Return ``(camera_index, resolution)`` while the monitor holds a camera open."""
        with self._lock:
            if not self._running or self._paused_for_lock:
                return None
            res: tuple[int, int] | None = None
            if (
                self._latest_frame is not None
                and hasattr(self._latest_frame, "shape")
                and len(self._latest_frame.shape) >= 2
            ):
                h, w = int(self._latest_frame.shape[0]), int(self._latest_frame.shape[1])
                if w > 0 and h > 0:
                    res = (w, h)
            return self._config.camera_index, res

    @property
    def last_owner_seen(self) -> float | None:
        """Return monotonic timestamp when the owner was last confirmed present."""
        with self._lock:
            return self._sm.last_owner_seen

    def get_latest_jpeg(self, *, quality: int = 80) -> bytes | None:
        """Encode the latest preview frame as JPEG bytes (for Milestone 3 web UI streaming)."""
        frame = self.get_latest_frame()
        if frame is None:
            return None
        import cv2

        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return None
        return encoded.tobytes()

    def _open_grabber(self) -> _FrameGrabber | None:
        try:
            cap = self._camera_factory(self._config.camera_index)
        except Exception as exc:
            err = f"Camera open raised {type(exc).__name__}: {exc}"
            with self._locked_state():
                self._last_error = err
                self._sm.record_camera_error(self._clock(), err)
            return None

        if cap is None or not cap.isOpened():
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()
            err = f"Cannot open camera index {self._config.camera_index}."
            with self._locked_state():
                self._last_error = err
                self._sm.record_camera_error(self._clock(), err)
            return None

        return _FrameGrabber(cap)

    def _query_os_lock_state(self) -> bool | None:
        """Query the active ``ScreenLocker`` for real OS lock state."""
        if isinstance(self._locker, MacOSScreenLocker):
            return self._locker.is_screen_locked(camera_index=self._config.camera_index)
        checker = getattr(self._locker, "is_screen_locked", None)
        if checker is None:
            return None
        try:
            return checker()
        except Exception:
            return None

    def _probe_camera_readable(self) -> bool:
        cap = None
        try:
            cap = self._camera_factory(self._config.camera_index)
            if cap is not None and cap.isOpened():
                ret, _ = cap.read()
                return bool(ret)
            return False
        except Exception:
            return False
        finally:
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()

    def _default_wait_for_unlock(self, stop_event: threading.Event) -> bool:
        """Wait until the OS reports the desktop is unlocked (interruptible via ``stop_event``)."""
        if self._unlock_initial_delay > 0 and stop_event.wait(self._unlock_initial_delay):
            return False

        while not stop_event.is_set():
            locked = self._query_os_lock_state()
            if locked is False:
                return True
            if locked is None and self._probe_camera_readable():
                return True
            if stop_event.wait(max(0.05, self._unlock_poll_interval)):
                return False
        return False

    def _dispatch_alert_async(
        self,
        notifier: TelegramNotifier,
        snap_path: Path,
        reason: str,
    ) -> None:
        """Send an intruder Telegram alert on a bounded daemon thread without blocking lock/stop."""
        if not self._alert_slots.acquire(blocking=False):
            self._emit(
                "alert_failed",
                "Telegram alert skipped: too many alert requests already in flight.",
                reason=reason,
                error="Alert worker queue full.",
            )
            return

        def _worker() -> None:
            raw_token = getattr(notifier, "_token", "")
            token = raw_token if isinstance(raw_token, str) else ""
            try:
                notif = notifier.send_intruder_alert(snap_path, reason=reason)
            except Exception as exc:
                safe_error = redact_token(str(exc), token)
                logger.warning("Telegram alert worker raised exception: %s", safe_error)
                self._emit(
                    "alert_failed",
                    f"Telegram alert failed: {safe_error}",
                    reason=reason,
                    error=safe_error,
                )
            else:
                if notif.sent:
                    self._emit("alert_sent", "Telegram alert sent.", reason=reason)
                else:
                    safe_error = redact_token(notif.error, token)
                    self._emit(
                        "alert_failed",
                        f"Telegram alert failed: {safe_error}",
                        reason=reason,
                        error=safe_error,
                    )
            finally:
                self._alert_slots.release()

        thread = threading.Thread(
            target=_worker,
            name="face-lock-telegram-alert",
            daemon=True,
        )
        try:
            thread.start()
        except BaseException:
            self._alert_slots.release()
            raise

    def _handle_lock_action(
        self,
        action: LockAction,
        clean_frame: np.ndarray,
        stop_event: threading.Event,
        *,
        release_camera: Callable[[], None] | None = None,
    ) -> bool:
        """Confirm full-res (when needed), save snapshot, lock, release camera, then alert."""
        with self._lock:
            tolerance = self._config.tolerance
            known_encodings = self._known_encodings

        if action.requires_full_res_check:
            require_no_owner = action.reason != "shoulder_surf"
            try:
                if hasattr(self._recognizer, "confirm_full_res"):
                    still_unknown, owner_recognized = self._recognizer.confirm_full_res(
                        clean_frame,
                        known_encodings,
                        tolerance,
                        require_no_owner=require_no_owner,
                    )
                else:
                    still_unknown = self._recognizer.still_unknown_at_full_res(
                        clean_frame,
                        known_encodings,
                        tolerance,
                        require_no_owner=require_no_owner,
                    )
                    owner_recognized = (not still_unknown) and require_no_owner
            except Exception as exc:
                err = f"Full-res confirmation error: {type(exc).__name__}: {exc}"
                with self._locked_state():
                    self._last_error = err
                    self._sm.cancel_pending_lock(self._clock(), owner_recognized=False)
                    self._sm.record_camera_error(self._clock(), err)
                self._emit(
                    "recognition_error",
                    f"Full-res confirmation failed ({action.reason}): {err}",
                    reason=action.reason,
                    error=err,
                )
                return False

            aborted_by_owner = require_no_owner and owner_recognized
            if aborted_by_owner or not still_unknown:
                with self._locked_state():
                    self._sm.cancel_pending_lock(
                        self._clock(),
                        owner_recognized=owner_recognized,
                    )
                cancel_msg = (
                    f"Lock cancelled ({action.reason}) — owner recognized at full resolution."
                    if aborted_by_owner
                    else (
                        f"Lock cancelled ({action.reason}) — full-res re-check did not "
                        "confirm threat."
                    )
                )
                self._emit(
                    "lock_cancelled",
                    cancel_msg,
                    reason=action.reason,
                    owner_recognized=owner_recognized,
                )
                return False

        # Re-verify state right before locking/snapshotting so disarming or stopping
        # while confirm_full_res() was running never locks the screen or sends alerts.
        with self._locked_state():
            if stop_event.is_set() or self._sm.state != EngineState.ARMED:
                self._sm.cancel_pending_lock(self._clock(), owner_recognized=False)
                return False
            notifier = self._notifier
            snapshot_store = self._snapshot_store

        snap_path: Path | None = None
        if action.capture_snapshot:
            try:
                snap_path = snapshot_store.save_frame(clean_frame)
                with self._lock:
                    self._last_snapshot_path = snap_path
                self._emit(
                    "snapshot_saved",
                    f"Snapshot saved → {snap_path}",
                    path=str(snap_path),
                    reason=action.reason,
                )
            except Exception as exc:
                self._emit(
                    "snapshot_failed",
                    f"Failed to save snapshot: {exc}",
                    error=str(exc),
                )

        # Lock FIRST, release camera immediately, alert AFTER: network I/O must never
        # delay screen locking, hold the camera handle open, or block stop().
        self._emit("lock_triggered", f"Locking screen ({action.reason}).", reason=action.reason)
        lock_result: LockResult = self._locker.lock()
        with self._lock:
            if lock_result.success:
                self._last_lock_reason = action.reason
                self._last_error = ""
            else:
                self._last_error = lock_result.error

        if lock_result.success:
            if release_camera is not None:
                release_camera()
            self._emit(
                "lock_succeeded",
                f"Screen locked via {lock_result.locker}:{lock_result.method}.",
                reason=action.reason,
                locker=lock_result.locker,
                method=lock_result.method,
            )
        else:
            self._emit(
                "lock_failed",
                f"Screen lock failed ({lock_result.locker}): {lock_result.error}",
                reason=action.reason,
                locker=lock_result.locker,
                error=lock_result.error,
            )

        if action.send_alert and snap_path is not None and notifier.is_configured:
            self._dispatch_alert_async(notifier, snap_path, action.reason)

        return lock_result.success

    def _run_loop(self, stop_event: threading.Event) -> None:
        grabber: _FrameGrabber | None = None
        try:
            while not stop_event.is_set():
                if grabber is None:
                    grabber = self._open_grabber()
                    if grabber is None:
                        with self._lock:
                            in_error = self._sm.state == EngineState.CAMERA_ERROR
                        backoff = self._camera_retry_backoff if in_error else 0.2
                        stop_event.wait(backoff)
                        continue
                    grabber.wait_ready(timeout=1.0)

                ret, frame = grabber.read()
                if not ret or frame is None:
                    with self._locked_state():
                        err_transition = self._sm.record_camera_error(
                            self._clock(), "Camera frame read failed"
                        )
                    if err_transition.state == EngineState.CAMERA_ERROR:
                        # Release stalled capture so replugging USB camera or waking
                        # from sleep can reopen cleanly on the next iteration.
                        grabber.stop()
                        grabber = None
                        with self._lock:
                            self._latest_frame = None
                            self._latest_detections = ()
                        stop_event.wait(self._camera_retry_backoff)
                        continue
                    stop_event.wait(0.05)
                    continue

                with self._lock:
                    state_now = self._sm.state
                    tolerance = self._config.tolerance
                    interval = self._config.interval
                    mode = self._sm.mode
                    known_encodings = self._known_encodings

                # Keep preview alive while disarmed without running recognition.
                if state_now == EngineState.DISARMED:
                    disarmed_transition = StateTransition(state=EngineState.DISARMED)
                    preview = (
                        _draw_preview_overlay(frame, None, disarmed_transition, mode, 1)
                        if self._annotate_preview
                        else frame
                    )
                    with self._lock:
                        self._latest_frame = preview
                        self._latest_detections = ()
                    stop_event.wait(max(0.05, interval))
                    continue

                clean_frame = frame
                try:
                    analysis = self._recognizer.analyze_frame(
                        clean_frame, known_encodings, tolerance
                    )
                except Exception as exc:
                    err = f"Frame recognition error: {type(exc).__name__}: {exc}"
                    with self._locked_state():
                        self._last_error = err
                        err_transition = self._sm.record_camera_error(self._clock(), err)
                    if err_transition.state == EngineState.CAMERA_ERROR:
                        grabber.stop()
                        grabber = None
                        with self._lock:
                            self._latest_frame = None
                            self._latest_detections = ()
                        stop_event.wait(self._camera_retry_backoff)
                        continue
                    stop_event.wait(0.1)
                    continue

                obs = FrameObservation(
                    owner_present=analysis.owner_present,
                    unknown_present=analysis.unknown_present,
                    face_count=analysis.face_count,
                )

                now = self._clock()
                with self._locked_state():
                    transition = self._sm.evaluate(obs, now)
                    active_streak_limit = (
                        self._config.shoulder_surf_streak
                        if self._sm.mode == GuardMode.SHOULDER_SURF
                        else self._config.streak_limit
                    )
                    current_mode = self._sm.mode

                if transition.grace_suppressed and (now - self._last_grace_log) >= 1.0:
                    self._last_grace_log = now
                    self._emit("grace_suppressed", transition.message)

                if self._annotate_preview:
                    preview = _draw_preview_overlay(
                        clean_frame,
                        analysis,
                        transition,
                        current_mode,
                        active_streak_limit,
                    )
                else:
                    preview = clean_frame

                detections_cache = tuple(
                    (det.location, det.is_known) for det in analysis.detections
                )
                with self._lock:
                    self._latest_frame = preview
                    self._latest_detections = detections_cache

                if transition.action is not None:

                    def _release_camera() -> None:
                        nonlocal grabber
                        if grabber is not None:
                            grabber.stop()
                            grabber = None

                    locked = self._handle_lock_action(
                        transition.action,
                        clean_frame,
                        stop_event,
                        release_camera=_release_camera,
                    )
                    if locked and not stop_event.is_set():
                        # Camera handle is already released right after lock() (idempotent
                        # fallback here) strictly BEFORE publishing paused_for_lock = True
                        # so any caller or UI observing paused_for_lock is guaranteed the
                        # camera is closed (NO os.execv; UI + tray stay alive).
                        _release_camera()
                        with self._lock:
                            if stop_event.is_set():
                                break
                            self._paused_for_lock = True
                            self._latest_frame = None
                            self._latest_detections = ()
                        self._emit(
                            "paused_for_unlock",
                            "Monitoring paused — waiting for screen unlock.",
                        )

                        waiter = (
                            self._unlock_waiter
                            if self._unlock_waiter is not None
                            else self._default_wait_for_unlock
                        )
                        unlocked = waiter(stop_event)
                        with self._locked_state():
                            self._paused_for_lock = False
                            if unlocked and not stop_event.is_set():
                                self._sm.reset_timers_after_unlock(self._clock())
                        if unlocked and not stop_event.is_set():
                            self._emit(
                                "resumed",
                                "Screen unlocked — reopening camera and resuming.",
                            )
                        continue

                # Skip idle interval while building an unknown-face streak for fast reaction.
                if transition.unknown_streak == 0 and interval > 0:
                    stop_event.wait(interval)
        finally:
            if grabber is not None:
                grabber.stop()
            with self._lock:
                if self._stop_event is stop_event:
                    self._running = False
                    self._paused_for_lock = False
                    self._thread = None
                    self._stop_event = None
                    self._latest_frame = None
                    self._latest_detections = ()
