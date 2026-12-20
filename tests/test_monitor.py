"""Unit tests for thread-safe MonitorEngine controller, lock ordering, and recovery."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from face_lock.config import AppConfig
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
        assert call_order == ["snapshot", "lock", "telegram"]
        assert len(cameras_created) == 1
        assert cameras_created[0].released is True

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
        assert engine.get_status().last_lock_reason == "walk_away"
    finally:
        engine.stop()

    assert alert_called is False
    assert snaps.list_snapshots() == []
