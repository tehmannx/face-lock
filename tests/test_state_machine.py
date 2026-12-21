"""Unit tests for the deterministic 3-mode guard state machine."""

from __future__ import annotations

import pytest

from face_lock.state_machine import (
    EngineState,
    FrameObservation,
    GuardMode,
    GuardStateMachine,
    StateMachineConfig,
)

OWNER_ONLY = FrameObservation(owner_present=True, unknown_present=False, face_count=1)
UNKNOWN_ONLY = FrameObservation(owner_present=False, unknown_present=True, face_count=1)
OWNER_AND_UNKNOWN = FrameObservation(owner_present=True, unknown_present=True, face_count=2)
NO_FACE = FrameObservation(owner_present=False, unknown_present=False, face_count=0)


class TestIntruderGuardMode:
    def test_locks_after_consecutive_unknown_frames_outside_grace(self) -> None:
        sm = GuardStateMachine(StateMachineConfig(mode=GuardMode.INTRUDER_GUARD, streak_limit=2))
        sm.arm(now=0.0)

        t1 = sm.evaluate(UNKNOWN_ONLY, now=1.0)
        assert t1.action is None
        assert t1.unknown_streak == 1

        t2 = sm.evaluate(UNKNOWN_ONLY, now=1.2)
        assert t2.action is not None
        assert t2.action.reason == "intruder"
        assert t2.action.capture_snapshot is True
        assert t2.action.send_alert is True
        assert t2.action.requires_full_res_check is True
        assert t2.unknown_streak == 0

    def test_no_face_resets_streak_and_never_locks(self) -> None:
        sm = GuardStateMachine(StateMachineConfig(mode=GuardMode.INTRUDER_GUARD, streak_limit=2))
        sm.arm(now=0.0)

        t1 = sm.evaluate(UNKNOWN_ONLY, now=1.0)
        assert t1.unknown_streak == 1

        t2 = sm.evaluate(NO_FACE, now=1.2)
        assert t2.action is None
        assert t2.unknown_streak == 0

        # Long absence without faces still never locks in intruder_guard mode.
        t3 = sm.evaluate(NO_FACE, now=500.0)
        assert t3.action is None
        assert t3.unknown_streak == 0

        # Next unknown frame starts at streak 1 again.
        t4 = sm.evaluate(UNKNOWN_ONLY, now=501.0)
        assert t4.action is None
        assert t4.unknown_streak == 1

    def test_owner_present_with_guest_does_not_lock(self) -> None:
        sm = GuardStateMachine(StateMachineConfig(mode=GuardMode.INTRUDER_GUARD, streak_limit=1))
        sm.arm(now=0.0)

        t1 = sm.evaluate(OWNER_AND_UNKNOWN, now=1.0)
        assert t1.action is None
        assert t1.unknown_streak == 0

    def test_owner_grace_window_suppresses_lock_until_expired(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(mode=GuardMode.INTRUDER_GUARD, streak_limit=2, owner_grace=5.0)
        )
        sm.arm(now=0.0)

        sm.evaluate(OWNER_ONLY, now=10.0)

        # Within 5.0s grace window -> suppressed.
        t_in_grace = sm.evaluate(UNKNOWN_ONLY, now=14.9)
        assert t_in_grace.action is None
        assert t_in_grace.grace_suppressed is True
        assert t_in_grace.unknown_streak == 0

        # Exactly at 5.0s -> outside grace, streak begins.
        t_after_1 = sm.evaluate(UNKNOWN_ONLY, now=15.0)
        assert t_after_1.action is None
        assert t_after_1.grace_suppressed is False
        assert t_after_1.unknown_streak == 1

        t_after_2 = sm.evaluate(UNKNOWN_ONLY, now=15.2)
        assert t_after_2.action is not None
        assert t_after_2.action.reason == "intruder"


class TestShoulderSurfMode:
    def test_locks_even_when_owner_present_and_bypasses_owner_grace(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(
                mode=GuardMode.SHOULDER_SURF,
                shoulder_surf_streak=1,
                owner_grace=10.0,
            )
        )
        sm.arm(now=0.0)

        sm.evaluate(OWNER_ONLY, now=5.0)

        # Immediately on next frame with owner STILL present -> locks immediately.
        t = sm.evaluate(OWNER_AND_UNKNOWN, now=5.1)
        assert t.action is not None
        assert t.action.reason == "shoulder_surf"
        assert t.action.capture_snapshot is True
        assert t.action.send_alert is True
        assert t.action.requires_full_res_check is True

    def test_respects_custom_shoulder_surf_streak(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(mode=GuardMode.SHOULDER_SURF, shoulder_surf_streak=2)
        )
        sm.arm(now=0.0)

        t1 = sm.evaluate(OWNER_AND_UNKNOWN, now=1.0)
        assert t1.action is None
        assert t1.unknown_streak == 1

        # Bystander leaves -> streak resets.
        t2 = sm.evaluate(OWNER_ONLY, now=1.2)
        assert t2.action is None
        assert t2.unknown_streak == 0

        # Two consecutive frames trigger lock.
        assert sm.evaluate(OWNER_AND_UNKNOWN, now=2.0).action is None
        t4 = sm.evaluate(OWNER_AND_UNKNOWN, now=2.2)
        assert t4.action is not None
        assert t4.action.reason == "shoulder_surf"


class TestWalkAwayMode:
    def test_locks_after_walk_away_seconds_from_armed_at_when_owner_never_seen(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(mode=GuardMode.WALK_AWAY, walk_away_seconds=30.0)
        )
        sm.arm(now=100.0)

        t_before = sm.evaluate(NO_FACE, now=129.9)
        assert t_before.action is None
        assert t_before.absence_seconds == pytest.approx(29.9)

        t_at = sm.evaluate(NO_FACE, now=130.0)
        assert t_at.action is not None
        assert t_at.action.reason == "walk_away"
        assert t_at.action.capture_snapshot is False
        assert t_at.action.send_alert is False
        assert t_at.action.requires_full_res_check is False

    def test_locks_after_walk_away_seconds_from_last_owner_seen(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(mode=GuardMode.WALK_AWAY, walk_away_seconds=30.0)
        )
        sm.arm(now=0.0)

        sm.evaluate(OWNER_ONLY, now=10.0)

        assert sm.evaluate(NO_FACE, now=39.9).action is None
        t_lock = sm.evaluate(NO_FACE, now=40.0)
        assert t_lock.action is not None
        assert t_lock.action.reason == "walk_away"
        assert t_lock.action.capture_snapshot is False
        assert t_lock.action.send_alert is False

    def test_unknown_face_during_walk_away_triggers_intruder_snapshot_and_alert(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(
                mode=GuardMode.WALK_AWAY,
                walk_away_seconds=30.0,
                owner_grace=5.0,
                streak_limit=2,
            )
        )
        sm.arm(now=0.0)
        sm.evaluate(OWNER_ONLY, now=10.0)

        # Unknown face appears 10s later (well before 30s walk-away timeout).
        t1 = sm.evaluate(UNKNOWN_ONLY, now=20.0)
        assert t1.action is None
        assert t1.unknown_streak == 1

        t2 = sm.evaluate(UNKNOWN_ONLY, now=20.2)
        assert t2.action is not None
        assert t2.action.reason == "intruder"
        assert t2.action.capture_snapshot is True
        assert t2.action.send_alert is True

    def test_switching_to_walk_away_does_not_immediately_lock_from_old_armed_at(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(mode=GuardMode.INTRUDER_GUARD, walk_away_seconds=30.0)
        )
        sm.arm(now=0.0)
        sm.set_mode(GuardMode.WALK_AWAY, now=100.0)

        assert sm.evaluate(NO_FACE, now=129.0).action is None
        t_lock = sm.evaluate(NO_FACE, now=130.0)
        assert t_lock.action is not None
        assert t_lock.action.reason == "walk_away"


class TestCooldownArmDisarmAndCameraError:
    def test_lock_cooldown_suppresses_repeated_locks_and_cancel_restores_cooldown(self) -> None:
        sm = GuardStateMachine(
            StateMachineConfig(
                mode=GuardMode.INTRUDER_GUARD,
                streak_limit=1,
                lock_cooldown=15.0,
            )
        )
        sm.arm(now=0.0)

        first = sm.evaluate(UNKNOWN_ONLY, now=10.0)
        assert first.action is not None

        # Within 15s cooldown -> suppressed.
        suppressed = sm.evaluate(UNKNOWN_ONLY, now=24.9)
        assert suppressed.action is None
        assert suppressed.cooldown_suppressed is True

        # At 15s -> allowed again.
        second = sm.evaluate(UNKNOWN_ONLY, now=25.0)
        assert second.action is not None

        # Cancelling pending lock restores previous lock timestamp (10.0),
        # so 25.5 is NOT in cooldown.
        sm.cancel_pending_lock(now=25.1, owner_recognized=False)
        third = sm.evaluate(UNKNOWN_ONLY, now=25.5)
        assert third.action is not None

    def test_disarm_prevents_locks_until_rearmed(self) -> None:
        events: list[tuple[EngineState, EngineState, str]] = []
        sm = GuardStateMachine(
            StateMachineConfig(mode=GuardMode.INTRUDER_GUARD, streak_limit=1),
            on_state_change=lambda old, new, reason: events.append((old, new, reason)),
        )
        assert sm.state == EngineState.DISARMED
        assert sm.evaluate(UNKNOWN_ONLY, now=1.0).action is None

        sm.arm(now=2.0)
        assert sm.state == EngineState.ARMED

        sm.disarm(now=3.0)
        assert sm.state == EngineState.DISARMED
        assert sm.evaluate(UNKNOWN_ONLY, now=4.0).action is None

        assert events == [
            (EngineState.DISARMED, EngineState.ARMED, "armed"),
            (EngineState.ARMED, EngineState.DISARMED, "disarmed"),
        ]

    def test_camera_error_failsafe_and_recovery(self) -> None:
        state_changes: list[tuple[EngineState, EngineState]] = []
        camera_errors: list[tuple[int, str]] = []

        sm = GuardStateMachine(
            StateMachineConfig(camera_error_threshold=3),
            on_state_change=lambda old, new, _: state_changes.append((old, new)),
            on_camera_error=lambda count, err: camera_errors.append((count, err)),
        )
        sm.arm(now=0.0)

        t1 = sm.record_camera_error(now=1.0, error="read failed")
        t2 = sm.record_camera_error(now=2.0, error="read failed")
        assert t1.state == EngineState.ARMED
        assert t2.state == EngineState.ARMED
        assert camera_errors == []

        t3 = sm.record_camera_error(now=3.0, error="device unplugged")
        assert t3.state == EngineState.CAMERA_ERROR
        assert t3.camera_error_count == 3
        assert camera_errors == [(3, "device unplugged")]

        # Additional errors stay in CAMERA_ERROR without re-spamming on_camera_error.
        t4 = sm.record_camera_error(now=4.0, error="device unplugged")
        assert t4.state == EngineState.CAMERA_ERROR
        assert len(camera_errors) == 1

        # Valid frame recovers cleanly to ARMED.
        recovered = sm.evaluate(OWNER_ONLY, now=5.0)
        assert recovered.state == EngineState.ARMED
        assert recovered.camera_error_count == 0
        assert (EngineState.ARMED, EngineState.CAMERA_ERROR) in state_changes
        assert (EngineState.CAMERA_ERROR, EngineState.ARMED) in state_changes

    def test_invalid_config_rejected(self) -> None:
        with pytest.raises(ValueError):
            StateMachineConfig(streak_limit=0)
        with pytest.raises(ValueError):
            StateMachineConfig(walk_away_seconds=0.0)
        with pytest.raises(ValueError):
            StateMachineConfig(owner_grace=-1.0)
        with pytest.raises(ValueError):
            StateMachineConfig(lock_cooldown=float("nan"))
        with pytest.raises(ValueError):
            StateMachineConfig(streak_limit=True)  # type: ignore[arg-type]
