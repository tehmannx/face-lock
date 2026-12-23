"""Unit tests for thread-safe MonitorEngine controller, lock ordering, and recovery."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from face_lock.config import AppConfig, ConfigError
from face_lock.lockers import LockResult
from face_lock.monitor import MonitorEngine, MonitorEvent
from face_lock.notifier import NotificationResult
from face_lock.recognizer import AnalysisResult, FaceDetection
from face_lock.snapshots import SnapshotStore
from face_lock.state_machine import EngineState, GuardMode


class _FakeCamera:
    def __init__(self, *, opened: bool = True, read_ok: bool = True) -> None:
        self._opened = opened
        self._read_ok = read_ok
        self.released = False
        self._frame = np.zeros((64, 64, 3), dtype=np.uint8)

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._read_ok:
            return True, self._frame.copy()
        return False, None

    def release(self) -> None:
        self.released = True


class _FakeRecognizer:
    def __init__(self, analysis: AnalysisResult, *, full_res_confirm: tuple[bool, bool]) -> None:
        self._analysis = analysis
        self._full_res_confirm = full_res_confirm

    def analyze_frame(self, frame_bgr, known_encodings, tolerance) -> AnalysisResult:
        return self._analysis

    def confirm_full_res(
        self, frame_bgr, known_encodings, tolerance, *, require_no_owner: bool = True
    ) -> tuple[bool, bool]:
        return self._full_res_confirm


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_lock_before_telegram_ordering_and_clean_camera_reopen_without_execv(
    tmp_path: Path,
) -> None:
    call_order: list[str] = []
    cameras_created: list[_FakeCamera] = []
    unlock_gate = threading.Event()
    resumed_event = threading.Event()
    alert_sent_event = threading.Event()
    events: list[MonitorEvent] = []

    def camera_factory(_index: int) -> _FakeCamera:
        cam = _FakeCamera(opened=True, read_ok=True)
        cameras_created.append(cam)
        return cam

    class _OrderedSnapshotStore(SnapshotStore):
        def save_frame(self, frame, *, now=None, encoder=None) -> Path:
            call_order.append("snapshot")
            return self.save_jpeg_bytes(b"\xff\xd8SNAP\xff\xd9", now=now)

    class _OrderedLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            call_order.append("lock")
            return LockResult(success=True, locker="mock", method="test")

    class _OrderedNotifier:
        is_configured = True

        def send_intruder_alert(
            self, snap_path: Path, reason: str = "intruder"
        ) -> NotificationResult:
            # Camera handle MUST already be released before Telegram dispatch runs.
            assert len(cameras_created) == 1
            assert cameras_created[0].released is True
            call_order.append("telegram")
            assert snap_path.is_file()
            return NotificationResult(sent=True)

    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.9),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )

    def fake_unlock_waiter(stop_event: threading.Event) -> bool:
        while not stop_event.is_set():
            if unlock_gate.wait(timeout=0.05):
                return True
        return False

    def on_event(ev: MonitorEvent) -> None:
        events.append(ev)
        if ev.kind == "alert_sent":
            alert_sent_event.set()
        if ev.kind == "resumed":
            resumed_event.set()

    config = AppConfig(
        mode=GuardMode.INTRUDER_GUARD,
        streak_limit=1,
        interval=0.01,
        lock_cooldown=60.0,  # prevent second lock after reopen during test
    )
    known = np.zeros((1, 128), dtype=np.float64)

    engine = MonitorEngine(
        known,
        config,
        recognizer=_FakeRecognizer(unknown_analysis, full_res_confirm=(True, False)),  # type: ignore[arg-type]
        locker=_OrderedLocker(),
        snapshot_store=_OrderedSnapshotStore(tmp_path / "snaps", max_snapshots=5),
        notifier=_OrderedNotifier(),  # type: ignore[arg-type]
        on_event=on_event,
        camera_factory=camera_factory,
        unlock_waiter=fake_unlock_waiter,
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        # Wait until engine pauses camera for unlock.
        assert _wait_until(lambda: engine.get_status().paused_for_lock is True)
        assert len(cameras_created) == 1
        assert cameras_created[0].released is True
        # Wait deterministically for the async Telegram alert worker to finish.
        assert alert_sent_event.wait(timeout=3.0)
        assert call_order == ["snapshot", "lock", "telegram"]

        # Signal screen unlock -> camera reopens cleanly in the SAME process!
        unlock_gate.set()
        assert resumed_event.wait(timeout=3.0)
        assert _wait_until(lambda: len(cameras_created) >= 2)
        assert engine.get_status().paused_for_lock is False
        assert engine.get_status().running is True
    finally:
        engine.stop()

    assert all(cam.released for cam in cameras_created)


def test_engine_controls_arm_disarm_set_mode_and_latest_frame(tmp_path: Path) -> None:
    owner_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=True, min_distance=0.2),),
        owner_present=True,
        unknown_present=False,
        face_count=1,
    )

    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

    engine = MonitorEngine(
        np.zeros((2, 128), dtype=np.float64),
        AppConfig(interval=0.01),
        recognizer=_FakeRecognizer(owner_analysis, full_res_confirm=(False, True)),  # type: ignore[arg-type]
        locker=_NoopLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        annotate_preview=False,
    )

    engine.start(armed=False)
    try:
        assert engine.get_status().state == EngineState.DISARMED
        assert _wait_until(lambda: engine.get_latest_frame() is not None)

        engine.arm()
        assert engine.get_status().state == EngineState.ARMED

        engine.set_mode(GuardMode.SHOULDER_SURF)
        assert engine.get_status().mode == GuardMode.SHOULDER_SURF

        engine.disarm()
        assert engine.get_status().state == EngineState.DISARMED

        status_dict = engine.get_status().to_dict()
        assert status_dict["encodings_count"] == 2
        assert status_dict["mode"] == "shoulder_surf"
    finally:
        engine.stop()
    assert engine.get_status().running is False


def test_camera_read_failures_transition_engine_to_camera_error(tmp_path: Path) -> None:
    error_events: list[MonitorEvent] = []

    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(interval=0.01, camera_error_threshold=2),
        recognizer=_FakeRecognizer(
            AnalysisResult((), False, False, 0),
            full_res_confirm=(False, False),
        ),  # type: ignore[arg-type]
        locker=_NoopLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=False),
        on_event=lambda ev: error_events.append(ev) if ev.kind == "camera_error" else None,
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert _wait_until(lambda: engine.get_status().state == EngineState.CAMERA_ERROR)
        assert len(error_events) == 1
    finally:
        engine.stop()


def test_full_res_cancellation_skips_snapshot_lock_and_alert(tmp_path: Path) -> None:
    cancelled_events: list[MonitorEvent] = []
    lock_called = False
    alert_called = False

    class _SpyLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            nonlocal lock_called
            lock_called = True
            return LockResult(success=True, locker="mock", method="test")

    class _SpyNotifier:
        is_configured = True

        def send_intruder_alert(
            self, snap_path: Path, reason: str = "intruder"
        ) -> NotificationResult:
            nonlocal alert_called
            alert_called = True
            return NotificationResult(sent=True)

    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.8),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )
    snaps = SnapshotStore(tmp_path / "snaps")
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(streak_limit=1, interval=0.01),
        recognizer=_FakeRecognizer(unknown_analysis, full_res_confirm=(False, True)),  # type: ignore[arg-type]
        locker=_SpyLocker(),
        snapshot_store=snaps,
        notifier=_SpyNotifier(),  # type: ignore[arg-type]
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        on_event=lambda ev: cancelled_events.append(ev) if ev.kind == "lock_cancelled" else None,
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert _wait_until(lambda: len(cancelled_events) >= 1)
    finally:
        engine.stop()

    assert lock_called is False
    assert alert_called is False
    assert snaps.list_snapshots() == []


def test_walk_away_locks_without_snapshot_or_telegram_alert(tmp_path: Path) -> None:
    now_value = [0.0]
    lock_called = threading.Event()
    alert_called = False

    def fake_clock() -> float:
        return now_value[0]

    class _SpyLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            lock_called.set()
            return LockResult(success=True, locker="mock", method="test")

    class _SpyNotifier:
        is_configured = True

        def send_intruder_alert(
            self, snap_path: Path, reason: str = "intruder"
        ) -> NotificationResult:
            nonlocal alert_called
            alert_called = True
            return NotificationResult(sent=True)

    snaps = SnapshotStore(tmp_path / "snaps")
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(mode=GuardMode.WALK_AWAY, walk_away_seconds=30.0, interval=0.01),
        recognizer=_FakeRecognizer(
            AnalysisResult((), False, False, 0),
            full_res_confirm=(False, False),
        ),  # type: ignore[arg-type]
        locker=_SpyLocker(),
        snapshot_store=snaps,
        notifier=_SpyNotifier(),  # type: ignore[arg-type]
        clock=fake_clock,
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        unlock_waiter=lambda stop_ev: not stop_ev.wait(0.2),
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        # Advance deterministic clock past walk_away_seconds.
        now_value[0] = 31.0
        assert lock_called.wait(timeout=3.0)
        assert _wait_until(lambda: engine.get_status().last_lock_reason == "walk_away")
    finally:
        engine.stop()

    assert alert_called is False
    assert snaps.list_snapshots() == []


def test_default_unlock_wait_respects_locker_is_screen_locked(tmp_path: Path) -> None:
    lock_states = iter([True, True, False])
    probe_calls = 0
    cameras_created: list[_FakeCamera] = []
    resumed_event = threading.Event()

    def camera_factory(_index: int) -> _FakeCamera:
        cam = _FakeCamera(opened=True, read_ok=True)
        cameras_created.append(cam)
        return cam

    class _StateCheckingLocker:
        @property
        def name(self) -> str:
            return "windows"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="windows", method="user32.LockWorkStation")

        def is_screen_locked(self) -> bool | None:
            nonlocal probe_calls
            probe_calls += 1
            return next(lock_states, False)

    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.9),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(streak_limit=1, interval=0.01, lock_cooldown=60.0),
        recognizer=_FakeRecognizer(unknown_analysis, full_res_confirm=(True, False)),  # type: ignore[arg-type]
        locker=_StateCheckingLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=camera_factory,
        on_event=lambda ev: resumed_event.set() if ev.kind == "resumed" else None,
        annotate_preview=False,
        unlock_initial_delay=0.0,
        unlock_poll_interval=0.02,
    )

    engine.start(armed=True)
    try:
        assert resumed_event.wait(timeout=3.0)
        assert probe_calls >= 3
        assert _wait_until(lambda: len(cameras_created) >= 2)
        assert cameras_created[0].released is True
    finally:
        engine.stop()


def test_camera_error_auto_recovers_by_stopping_and_reopening_camera(tmp_path: Path) -> None:
    cameras_created: list[_FakeCamera] = []
    saw_error = threading.Event()
    recovered = threading.Event()

    def camera_factory(_index: int) -> _FakeCamera:
        # First camera fails all reads; second camera works (simulates USB replug / wake).
        read_ok = len(cameras_created) >= 1
        cam = _FakeCamera(opened=True, read_ok=read_ok)
        cameras_created.append(cam)
        return cam

    def on_event(ev: MonitorEvent) -> None:
        if ev.kind == "camera_error":
            saw_error.set()
        if (
            ev.kind == "state_changed"
            and ev.details.get("old_state") == "camera_error"
            and ev.details.get("new_state") == "armed"
        ):
            recovered.set()

    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

        def is_screen_locked(self) -> bool | None:
            return False

    owner_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=True, min_distance=0.2),),
        owner_present=True,
        unknown_present=False,
        face_count=1,
    )
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(interval=0.01, camera_error_threshold=2),
        recognizer=_FakeRecognizer(owner_analysis, full_res_confirm=(False, True)),  # type: ignore[arg-type]
        locker=_NoopLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=camera_factory,
        on_event=on_event,
        annotate_preview=False,
        camera_retry_backoff=0.05,
    )

    engine.start(armed=True)
    try:
        assert saw_error.wait(timeout=3.0)
        assert recovered.wait(timeout=3.0)
        assert engine.get_status().state == EngineState.ARMED
        assert len(cameras_created) >= 2
        assert cameras_created[0].released is True
    finally:
        engine.stop()


def test_update_settings_and_set_mode_are_atomic_on_invalid_input(tmp_path: Path) -> None:
    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

        def is_screen_locked(self) -> bool | None:
            return False

    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(
            mode=GuardMode.INTRUDER_GUARD,
            tolerance=0.55,
            owner_grace=5.0,
            walk_away_seconds=30.0,
            streak_limit=2,
        ),
        recognizer=_FakeRecognizer(
            AnalysisResult((), False, False, 0),
            full_res_confirm=(False, False),
        ),  # type: ignore[arg-type]
        locker=_NoopLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
    )

    # Valid tolerance paired with invalid walk_away_seconds must roll back ALL changes.
    with pytest.raises(ConfigError):
        engine.update_settings(tolerance=0.40, walk_away_seconds=-5.0)

    status = engine.get_status()
    assert status.tolerance == 0.55
    assert status.walk_away_seconds == 30.0
    assert status.mode == GuardMode.INTRUDER_GUARD
    assert status.streak_limit == 2

    with pytest.raises(ConfigError):
        engine.set_mode("not_a_mode")  # type: ignore[arg-type]
    assert engine.get_status().mode == GuardMode.INTRUDER_GUARD


def test_stop_timeout_prevents_concurrent_double_start(tmp_path: Path) -> None:
    entered_block = threading.Event()
    release_block = threading.Event()

    class _BlockingRecognizer:
        def analyze_frame(self, frame_bgr, known_encodings, tolerance) -> AnalysisResult:
            entered_block.set()
            release_block.wait(timeout=5.0)
            return AnalysisResult((), False, False, 0)

        def confirm_full_res(
            self, frame_bgr, known_encodings, tolerance, *, require_no_owner: bool = True
        ) -> tuple[bool, bool]:
            return False, False

    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

        def is_screen_locked(self) -> bool | None:
            return False

    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(interval=0.01),
        recognizer=_BlockingRecognizer(),  # type: ignore[arg-type]
        locker=_NoopLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert entered_block.wait(timeout=3.0)
        # stop() times out while worker is still blocked in analyze_frame.
        engine.stop(timeout=0.05)

        # Must refuse a concurrent start() while prior worker thread is still alive.
        with pytest.raises(RuntimeError, match="still alive"):
            engine.start(armed=True)
    finally:
        release_block.set()
        engine.stop(timeout=3.0)

    # Once prior thread cleanly exited, restarting with a fresh per-run stop_event works.
    assert engine.get_status().running is False
    engine.start(armed=True)
    try:
        assert engine.get_status().running is True
    finally:
        engine.stop(timeout=3.0)


def test_full_res_confirmation_exception_does_not_crash_monitor_loop(tmp_path: Path) -> None:
    recog_errors: list[MonitorEvent] = []
    lock_succeeded = threading.Event()
    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.9),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )

    class _FlakyFullResRecognizer:
        def __init__(self) -> None:
            self.confirm_calls = 0

        def analyze_frame(self, frame_bgr, known_encodings, tolerance) -> AnalysisResult:
            return unknown_analysis

        def confirm_full_res(
            self, frame_bgr, known_encodings, tolerance, *, require_no_owner: bool = True
        ) -> tuple[bool, bool]:
            self.confirm_calls += 1
            if self.confirm_calls == 1:
                raise RuntimeError("transient full-res dlib failure")
            return True, False

    class _SpyLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            lock_succeeded.set()
            return LockResult(success=True, locker="mock", method="test")

        def is_screen_locked(self) -> bool | None:
            return False

    def on_event(ev: MonitorEvent) -> None:
        if ev.kind == "recognition_error":
            recog_errors.append(ev)

    recognizer = _FlakyFullResRecognizer()
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(streak_limit=1, interval=0.01, lock_cooldown=60.0),
        recognizer=recognizer,  # type: ignore[arg-type]
        locker=_SpyLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        unlock_waiter=lambda stop_ev: not stop_ev.wait(0.2),
        on_event=on_event,
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        # First confirmation raises -> caught without killing loop; next frame confirms & locks.
        assert lock_succeeded.wait(timeout=3.0)
        assert len(recog_errors) == 1
        assert "transient full-res dlib failure" in recog_errors[0].message
        assert recognizer.confirm_calls >= 2
        assert engine.get_status().running is True
    finally:
        engine.stop()


def test_disarm_during_confirm_full_res_cancels_lock_and_alerts(tmp_path: Path) -> None:
    """QA-001: Disarming mid-confirm_full_res must never snapshot, lock, or alert."""
    entered_confirm = threading.Event()
    allow_confirm_return = threading.Event()
    lock_calls: list[str] = []
    alert_calls: list[str] = []

    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.9),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )

    class _SlowConfirmRecognizer:
        def analyze_frame(self, frame_bgr, known_encodings, tolerance) -> AnalysisResult:
            return unknown_analysis

        def confirm_full_res(
            self, frame_bgr, known_encodings, tolerance, *, require_no_owner: bool = True
        ) -> tuple[bool, bool]:
            entered_confirm.set()
            allow_confirm_return.wait(timeout=5.0)
            return True, False

    class _SpyLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            lock_calls.append("locked")
            return LockResult(success=True, locker="mock", method="test")

        def is_screen_locked(self) -> bool | None:
            return False

    class _SpyNotifier:
        is_configured = True

        def send_intruder_alert(self, snap_path: Path, reason: str = "intruder"):
            alert_calls.append(reason)
            return NotificationResult(sent=True, error="")

    snaps_dir = tmp_path / "snaps"
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(streak_limit=1, interval=0.01),
        recognizer=_SlowConfirmRecognizer(),  # type: ignore[arg-type]
        locker=_SpyLocker(),
        snapshot_store=SnapshotStore(snaps_dir),
        notifier=_SpyNotifier(),  # type: ignore[arg-type]
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert entered_confirm.wait(timeout=3.0)
        engine.disarm()
        allow_confirm_return.set()
        time.sleep(0.15)
        assert lock_calls == []
        assert alert_calls == []
        assert not snaps_dir.exists() or list(snaps_dir.iterdir()) == []
    finally:
        allow_confirm_return.set()
        engine.stop()


def test_intruder_guard_full_res_owner_rescue_aborts_lock_and_refreshes_owner_grace(
    tmp_path: Path,
) -> None:
    """In INTRUDER_GUARD, recognizing owner at full res aborts lock and refreshes owner_grace."""
    now_value = [100.0]
    cancelled_events: list[MonitorEvent] = []
    lock_calls: list[str] = []
    alert_calls: list[str] = []

    unknown_downscaled = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.7),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )

    class _OwnerRescuedRecognizer:
        def analyze_frame(self, frame_bgr, known_encodings, tolerance) -> AnalysisResult:
            return unknown_downscaled

        def confirm_full_res(
            self, frame_bgr, known_encodings, tolerance, *, require_no_owner: bool = True
        ) -> tuple[bool, bool]:
            # Full-res recognizes the owner alongside an unknown face:
            # - INTRUDER_GUARD (require_no_owner=True) -> owner rescue!
            # - SHOULDER_SURF (require_no_owner=False) -> still locks!
            return (not require_no_owner), True

    class _SpyLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            lock_calls.append("locked")
            return LockResult(success=True, locker="mock", method="test")

        def is_screen_locked(self) -> bool | None:
            return False

    class _SpyNotifier:
        is_configured = True

        def send_intruder_alert(self, snap_path: Path, reason: str = "intruder"):
            alert_calls.append(reason)
            return NotificationResult(sent=True)

    snaps = SnapshotStore(tmp_path / "snaps")
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(mode=GuardMode.INTRUDER_GUARD, streak_limit=1, owner_grace=5.0, interval=0.01),
        recognizer=_OwnerRescuedRecognizer(),  # type: ignore[arg-type]
        locker=_SpyLocker(),
        snapshot_store=snaps,
        notifier=_SpyNotifier(),  # type: ignore[arg-type]
        clock=lambda: now_value[0],
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        on_event=lambda ev: cancelled_events.append(ev) if ev.kind == "lock_cancelled" else None,
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert _wait_until(lambda: len(cancelled_events) >= 1)
        assert cancelled_events[0].details.get("owner_recognized") is True
        assert engine.last_owner_seen == 100.0
        assert engine.get_status().unknown_streak == 0
        # Zero-cost cached detections are available alongside the clean frame.
        frame, dets = engine.get_latest_frame_and_detections()
        assert frame is not None
        assert dets == (((10, 40, 40, 10), False),)
    finally:
        engine.stop()

    assert lock_calls == []
    assert alert_calls == []
    assert snaps.list_snapshots() == []

    # Now verify SHOULDER_SURF still locks immediately when both owner and unknown are present!
    surf_locked = threading.Event()

    class _SurfLocker(_SpyLocker):
        def lock(self) -> LockResult:
            surf_locked.set()
            return super().lock()

    surf_engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(
            mode=GuardMode.SHOULDER_SURF,
            shoulder_surf_streak=1,
            interval=0.01,
            lock_cooldown=60.0,
        ),
        recognizer=_OwnerRescuedRecognizer(),  # type: ignore[arg-type]
        locker=_SurfLocker(),
        snapshot_store=SnapshotStore(tmp_path / "surf_snaps"),
        notifier=_SpyNotifier(),  # type: ignore[arg-type]
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        unlock_waiter=lambda stop_ev: not stop_ev.wait(0.2),
        annotate_preview=False,
    )
    surf_engine.start(armed=True)
    try:
        assert surf_locked.wait(timeout=3.0)
        assert _wait_until(lambda: surf_engine.get_status().last_lock_reason == "shoulder_surf")
    finally:
        surf_engine.stop()


def test_monitor_clahe_full_res_rescue_aborts_intruder_guard_while_shoulder_surf_locks(
    tmp_path: Path,
) -> None:
    """Real FaceRecognizer CLAHE rescue aborts backlit INTRUDER_GUARD lock & keeps snapshots raw."""
    from face_lock.recognizer import FaceRecognizer

    now_value = [250.0]
    owner_vec = np.zeros(128, dtype=np.float64)
    intruder_vec = np.ones(128, dtype=np.float64)
    known = np.zeros((1, 128), dtype=np.float64)

    # Backlit low-contrast 100x100 frame.
    grad = np.linspace(20, 40, 100, dtype=np.uint8)
    backlit_frame = np.broadcast_to(grad[:, None, None], (100, 100, 3)).copy()
    phone_box = (5, 35, 35, 5)
    owner_box = (55, 95, 95, 55)

    class _BacklitCam:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, backlit_frame.copy()

        def release(self) -> None:
            self.released = True

    class _FullResOnlyClaheBackend:
        """Downscaled frame misses owner; full-res CLAHE rescues owner."""

        def face_locations(self, rgb, model="hog"):
            # Downscaled (50x50) -> only sees unknown phone face even after CLAHE.
            if rgb.shape[0] < 80:
                return [(2, 18, 18, 2)]
            # Full-res (100x100): raw misses owner; CLAHE-enhanced sees owner too!
            if float(rgb.std()) <= 8.0:
                return [phone_box]
            return [phone_box, owner_box]

        def face_encodings(self, rgb, locations):
            return [owner_vec if loc == owner_box else intruder_vec for loc in locations]

        def face_distance(self, k, e):
            return np.linalg.norm(k - e, axis=1)

    cancelled: list[MonitorEvent] = []
    lock_calls: list[str] = []
    alert_calls: list[str] = []

    class _SpyLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            lock_calls.append("lock")
            return LockResult(success=True, locker="mock", method="test")

        def is_screen_locked(self) -> bool | None:
            return False

    class _SpyNotifier:
        is_configured = True

        def send_intruder_alert(self, snap_path: Path, reason: str = "intruder"):
            alert_calls.append(reason)
            return NotificationResult(sent=True)

    rec = FaceRecognizer(backend=_FullResOnlyClaheBackend(), detect_scale=0.5)
    snaps = SnapshotStore(tmp_path / "snaps")
    engine = MonitorEngine(
        known,
        AppConfig(mode=GuardMode.INTRUDER_GUARD, streak_limit=1, owner_grace=5.0, interval=0.01),
        recognizer=rec,
        locker=_SpyLocker(),
        snapshot_store=snaps,
        notifier=_SpyNotifier(),  # type: ignore[arg-type]
        clock=lambda: now_value[0],
        camera_factory=lambda _: _BacklitCam(),
        on_event=lambda ev: cancelled.append(ev) if ev.kind == "lock_cancelled" else None,
        annotate_preview=False,
    )
    engine.start(armed=True)
    try:
        assert _wait_until(lambda: len(cancelled) >= 1)
        assert cancelled[0].details.get("owner_recognized") is True
        assert engine.last_owner_seen == 250.0
    finally:
        engine.stop()

    assert lock_calls == []
    assert alert_calls == []
    assert snaps.list_snapshots() == []

    # SHOULDER_SURF must STILL lock and save the unenhanced raw frame!
    surf_locked = threading.Event()
    saved_frames: list[np.ndarray] = []

    class _RawCaptureStore(SnapshotStore):
        def save_frame(self, frame, *, now=None, encoder=None) -> Path:
            saved_frames.append(frame.copy())
            return self.save_jpeg_bytes(b"\xff\xd8RAW\xff\xd9", now=now)

    class _SurfLocker(_SpyLocker):
        def lock(self) -> LockResult:
            surf_locked.set()
            return super().lock()

    surf_engine = MonitorEngine(
        known,
        AppConfig(
            mode=GuardMode.SHOULDER_SURF,
            shoulder_surf_streak=1,
            interval=0.01,
            lock_cooldown=60.0,
        ),
        recognizer=rec,
        locker=_SurfLocker(),
        snapshot_store=_RawCaptureStore(tmp_path / "surf_snaps"),
        notifier=_SpyNotifier(),  # type: ignore[arg-type]
        camera_factory=lambda _: _BacklitCam(),
        unlock_waiter=lambda stop_ev: not stop_ev.wait(0.2),
        annotate_preview=False,
    )
    surf_engine.start(armed=True)
    try:
        assert surf_locked.wait(timeout=3.0)
    finally:
        surf_engine.stop()

    assert len(saved_frames) == 1
    np.testing.assert_array_equal(saved_frames[0], backlit_frame)


def test_on_event_callback_never_holds_engine_lock(tmp_path: Path) -> None:
    """P1: MonitorEngine must never hold self._lock while invoking on_event callbacks."""
    cameras_created: list[_FakeCamera] = []
    seen_kinds: list[str] = []
    lock_held_events: list[str] = []
    saw_camera_error = threading.Event()
    saw_recovery = threading.Event()
    engine_ref: list[MonitorEngine] = []

    def camera_factory(_index: int) -> _FakeCamera:
        # First camera fails reads (triggers CAMERA_ERROR), second succeeds (triggers recovery).
        cam = _FakeCamera(opened=True, read_ok=len(cameras_created) >= 1)
        cameras_created.append(cam)
        return cam

    def on_event(ev: MonitorEvent) -> None:
        seen_kinds.append(ev.kind)
        eng = engine_ref[0]
        acquired_on_other_thread: list[bool] = []

        # Calling get_status() directly inside on_event must never deadlock.
        _ = eng.get_status()

        def probe() -> None:
            # Use a bounded blocking acquire rather than blocking=False: if the emitting
            # thread (currently blocked in t.join()) holds the RLock, acquire(timeout=1.0)
            # deterministically times out and fails; if a third thread transiently holds
            # the lock for a few microseconds, acquire succeeds without false positives.
            got = eng._lock.acquire(timeout=1.0)
            acquired_on_other_thread.append(got)
            if got:
                eng._lock.release()
                # Calling get_status() from another thread must also never deadlock.
                _ = eng.get_status()

        t = threading.Thread(target=probe, daemon=True)
        t.start()
        t.join(timeout=2.0)
        if not acquired_on_other_thread or not acquired_on_other_thread[0]:
            lock_held_events.append(ev.kind)

        if ev.kind == "camera_error":
            saw_camera_error.set()
        if (
            ev.kind == "state_changed"
            and ev.details.get("old_state") == "camera_error"
            and ev.details.get("new_state") == "armed"
        ):
            saw_recovery.set()

    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

        def is_screen_locked(self) -> bool | None:
            return False

    owner_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=True, min_distance=0.2),),
        owner_present=True,
        unknown_present=False,
        face_count=1,
    )
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(interval=0.01, camera_error_threshold=2),
        recognizer=_FakeRecognizer(owner_analysis, full_res_confirm=(False, True)),  # type: ignore[arg-type]
        locker=_NoopLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        camera_factory=camera_factory,
        on_event=on_event,
        annotate_preview=False,
        camera_retry_backoff=0.05,
    )
    engine_ref.append(engine)

    engine.start(armed=True)
    try:
        assert saw_camera_error.wait(timeout=3.0)
        assert saw_recovery.wait(timeout=3.0)
        engine.set_mode(GuardMode.SHOULDER_SURF)
        engine.disarm()
        engine.arm()
    finally:
        engine.stop(timeout=3.0)

    assert lock_held_events == [], f"self._lock was held during on_event for: {lock_held_events}"
    for required_kind in (
        "state_changed",
        "started",
        "camera_error",
        "mode_changed",
        "disarmed",
        "armed",
        "stopped",
    ):
        assert required_kind in seen_kinds


def test_camera_released_immediately_and_stop_unblocked_during_slow_telegram(
    tmp_path: Path,
) -> None:
    """QA-003: Camera releases before slow Telegram I/O and engine.stop() never stalls."""
    cameras_created: list[_FakeCamera] = []
    telegram_started = threading.Event()
    telegram_release = threading.Event()
    camera_released_at_telegram: list[bool] = []

    def camera_factory(_index: int) -> _FakeCamera:
        cam = _FakeCamera(opened=True, read_ok=True)
        cameras_created.append(cam)
        return cam

    class _OrderedSnapshotStore(SnapshotStore):
        def save_frame(self, frame, *, now=None, encoder=None) -> Path:
            return self.save_jpeg_bytes(b"\xff\xd8SNAP\xff\xd9", now=now)

    class _FastLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="test")

    class _SlowBlockingNotifier:
        is_configured = True

        def send_intruder_alert(
            self, snap_path: Path, reason: str = "intruder"
        ) -> NotificationResult:
            camera_released_at_telegram.append(
                bool(cameras_created and cameras_created[0].released)
            )
            telegram_started.set()
            telegram_release.wait(timeout=10.0)
            return NotificationResult(sent=True)

    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.9),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )

    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(streak_limit=1, interval=0.01, lock_cooldown=60.0),
        recognizer=_FakeRecognizer(unknown_analysis, full_res_confirm=(True, False)),  # type: ignore[arg-type]
        locker=_FastLocker(),
        snapshot_store=_OrderedSnapshotStore(tmp_path / "snaps", max_snapshots=5),
        notifier=_SlowBlockingNotifier(),  # type: ignore[arg-type]
        camera_factory=camera_factory,
        unlock_waiter=lambda stop_ev: not stop_ev.wait(5.0),
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert telegram_started.wait(timeout=3.0)
        assert camera_released_at_telegram == [True]
        # Even while Telegram is still blocked, paused_for_lock becomes True promptly.
        assert _wait_until(lambda: engine.get_status().paused_for_lock is True)
        assert cameras_created[0].released is True

        # engine.stop() must complete promptly without waiting on blocked Telegram network I/O.
        t0 = time.monotonic()
        engine.stop(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert engine.get_status().running is False
    finally:
        telegram_release.set()
        engine.stop(timeout=2.0)


def test_failed_lock_leaves_last_lock_reason_unchanged(tmp_path: Path) -> None:
    """QA-007: Failed lock() must not overwrite last_lock_reason."""
    lock_failed_event = threading.Event()
    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=False, min_distance=0.9),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )

    class _FailingLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=False, locker="mock", method="test", error="locker failed")

    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(streak_limit=1, interval=0.01, lock_cooldown=60.0),
        recognizer=_FakeRecognizer(unknown_analysis, full_res_confirm=(True, False)),  # type: ignore[arg-type]
        locker=_FailingLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps", max_snapshots=5),
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        on_event=lambda ev: lock_failed_event.set() if ev.kind == "lock_failed" else None,
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert lock_failed_event.wait(timeout=3.0)
        status = engine.get_status()
        assert status.last_lock_reason is None
        assert status.last_error == "locker failed"
    finally:
        engine.stop()


def test_live_update_interval_and_snapshot_store_while_armed(tmp_path: Path) -> None:
    """QA-005: update_settings(interval=...) and update_snapshot_store() apply live while armed."""
    owner_analysis = AnalysisResult(
        detections=(FaceDetection(location=(10, 40, 40, 10), is_known=True, min_distance=0.2),),
        owner_present=True,
        unknown_present=False,
        face_count=1,
    )

    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

    store_v1 = SnapshotStore(tmp_path / "snaps_v1", max_snapshots=50)
    store_v2 = SnapshotStore(tmp_path / "snaps_v2", max_snapshots=3)

    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(interval=0.25, max_snapshots=50),
        recognizer=_FakeRecognizer(owner_analysis, full_res_confirm=(False, True)),  # type: ignore[arg-type]
        locker=_NoopLocker(),
        snapshot_store=store_v1,
        camera_factory=lambda _: _FakeCamera(opened=True, read_ok=True),
        annotate_preview=False,
    )

    engine.start(armed=True)
    try:
        assert _wait_until(lambda: engine.get_latest_frame() is not None)

        # Invalid interval is rejected atomically.
        with pytest.raises(ConfigError):
            engine.update_settings(interval=-0.5)
        assert engine._config.interval == 0.25

        # Valid live interval + snapshot_store updates apply immediately while running.
        engine.update_settings(interval=0.05)
        engine.update_snapshot_store(store_v2)
        assert engine._config.interval == 0.05
        assert engine._snapshot_store is store_v2
        assert engine._snapshot_store.max_snapshots == 3

        with pytest.raises(TypeError, match="SnapshotStore"):
            engine.update_snapshot_store("not_a_store")  # type: ignore[arg-type]
    finally:
        engine.stop()


def test_dispatch_alert_worker_redacts_token_on_exception(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """PR #5 P2: _dispatch_alert_async._worker() redacts bot tokens before emitting or logging."""
    secret_token = "987654321:AAH_SuperSecretBotToken_XYZ98765"
    emitted: list[MonitorEvent] = []
    done = threading.Event()

    def on_event(ev: MonitorEvent) -> None:
        emitted.append(ev)
        if ev.kind == "alert_failed":
            done.set()

    class _ExplodingNotifier:
        is_configured = True
        _token = secret_token

        def send_intruder_alert(self, snap_path: Path, reason: str = "intruder"):
            raise RuntimeError(
                f"Transport error talking to https://api.telegram.org/bot{secret_token}/sendPhoto "
                f"(raw={secret_token})"
            )

    class _NoopLocker:
        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            return LockResult(success=True, locker="mock", method="noop")

    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        AppConfig(),
        locker=_NoopLocker(),
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        on_event=on_event,
        annotate_preview=False,
    )

    with caplog.at_level("WARNING", logger="face_lock.monitor"):
        engine._dispatch_alert_async(
            _ExplodingNotifier(),  # type: ignore[arg-type]
            tmp_path / "snap.jpg",
            "intruder",
        )
        assert done.wait(timeout=3.0)

    failed_events = [ev for ev in emitted if ev.kind == "alert_failed"]
    assert len(failed_events) == 1
    ev = failed_events[0]
    assert secret_token not in ev.message
    assert secret_token not in str(ev.details.get("error", ""))
    assert "[REDACTED]" in ev.message
    assert "[REDACTED]" in str(ev.details.get("error", ""))
    assert secret_token not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_last_error_clears_on_camera_error_recovery_and_lock_success(tmp_path: Path) -> None:
    """QA-005: Stale _last_error clears on CAMERA_ERROR->ARMED recovery and successful lock."""
    open_calls = 0

    def flaky_camera_factory(_index: int) -> _FakeCamera:
        nonlocal open_calls
        open_calls += 1
        # Fail first 2 opens to cross camera_error_threshold=2, then succeed.
        return _FakeCamera(opened=(open_calls >= 3), read_ok=True)

    owner_analysis = AnalysisResult(
        detections=(FaceDetection(location=(5, 25, 25, 5), is_known=True, min_distance=0.1),),
        owner_present=True,
        unknown_present=False,
        face_count=1,
    )
    unknown_analysis = AnalysisResult(
        detections=(FaceDetection(location=(5, 25, 25, 5), is_known=False, min_distance=0.9),),
        owner_present=False,
        unknown_present=True,
        face_count=1,
    )

    class _SwitchableRecognizer:
        def __init__(self) -> None:
            self.analysis = owner_analysis

        def analyze_frame(self, frame_bgr, known_encodings, tolerance) -> AnalysisResult:
            return self.analysis

        def confirm_full_res(
            self, frame_bgr, known_encodings, tolerance, *, require_no_owner: bool = True
        ) -> tuple[bool, bool]:
            return (True, False)

    class _FailThenSucceedLocker:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self) -> str:
            return "mock"

        def lock(self) -> LockResult:
            self.calls += 1
            if self.calls == 1:
                return LockResult(success=False, locker="mock", error="simulated lock failure")
            return LockResult(success=True, locker="mock", method="test")

    rec = _SwitchableRecognizer()
    locker = _FailThenSucceedLocker()
    unlock_gate = threading.Event()
    saw_camera_error = threading.Event()
    recovered_to_armed = threading.Event()
    saw_lock_failed = threading.Event()
    saw_lock_succeeded = threading.Event()

    def on_event(ev: MonitorEvent) -> None:
        if ev.kind == "camera_error":
            saw_camera_error.set()
        elif ev.kind == "state_changed" and (
            ev.details.get("old_state") == "camera_error"
            and ev.details.get("new_state") == "armed"
        ):
            recovered_to_armed.set()
        elif ev.kind == "lock_failed":
            saw_lock_failed.set()
        elif ev.kind == "lock_succeeded":
            saw_lock_succeeded.set()

    def unlock_waiter(stop_event: threading.Event) -> bool:
        while not stop_event.is_set():
            if unlock_gate.wait(timeout=0.05):
                return True
        return False

    cfg = AppConfig(
        mode=GuardMode.SHOULDER_SURF,
        interval=0.01,
        shoulder_surf_streak=1,
        lock_cooldown=0.0,
        camera_error_threshold=2,
    )
    engine = MonitorEngine(
        np.zeros((1, 128), dtype=np.float64),
        cfg,
        recognizer=rec,  # type: ignore[arg-type]
        locker=locker,
        snapshot_store=SnapshotStore(tmp_path / "snaps"),
        on_event=on_event,
        camera_factory=flaky_camera_factory,
        unlock_waiter=unlock_waiter,
        annotate_preview=False,
        camera_retry_backoff=0.02,
    )

    engine.start(armed=True)
    try:
        assert saw_camera_error.wait(timeout=3.0)
        assert recovered_to_armed.wait(timeout=3.0)
        assert _wait_until(
            lambda: engine.get_status().state == EngineState.ARMED
            and engine.get_status().last_error == ""
        )

        # Trigger unknown face -> first lock fails (sets last_error), second succeeds (clears it).
        rec.analysis = unknown_analysis
        assert saw_lock_failed.wait(timeout=3.0)
        assert saw_lock_succeeded.wait(timeout=3.0)
        st = engine.get_status()
        assert st.last_error == ""
        assert st.last_lock_reason == "shoulder_surf"
    finally:
        unlock_gate.set()
        engine.stop()
