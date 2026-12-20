"""Pure, clock-injectable deterministic 3-mode guard state machine.

This module intentionally has zero OpenCV, filesystem, or OS side effects so it
can be exhaustively tested with deterministic clocks and plugged cleanly into
both the CLI monitor and Milestone 3's web UI / system tray.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Literal

LockReason = Literal["intruder", "shoulder_surf", "walk_away"]


class GuardMode(str, Enum):
    """Operating protection modes for FaceLock."""

    INTRUDER_GUARD = "intruder_guard"
    SHOULDER_SURF = "shoulder_surf"
    WALK_AWAY = "walk_away"


class EngineState(str, Enum):
    """Lifecycle states of the guard state machine."""

    DISARMED = "disarmed"
    ARMED = "armed"
    CAMERA_ERROR = "camera_error"


@dataclass(frozen=True)
class FrameObservation:
    """Recognition summary for a single processed camera frame."""

    owner_present: bool
    unknown_present: bool
    face_count: int = 0


@dataclass(frozen=True)
class LockAction:
    """Action emitted by the state machine when the screen should be locked."""

    reason: LockReason
    capture_snapshot: bool
    send_alert: bool
    requires_full_res_check: bool = True


@dataclass(frozen=True)
class StateTransition:
    """Result of evaluating one observation or lifecycle event."""

    state: EngineState
    action: LockAction | None = None
    unknown_streak: int = 0
    grace_suppressed: bool = False
    cooldown_suppressed: bool = False
    camera_error_count: int = 0
    absence_seconds: float = 0.0
    message: str = ""


def _validate_finite_float(
    name: str,
    value: float,
    *,
    minimum: float,
    exclusive: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if exclusive:
        if value <= minimum:
            raise ValueError(f"{name} must be > {minimum}, got {value!r}")
    elif value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")


def _validate_positive_int(name: str, value: int, *, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class StateMachineConfig:
    """Tuning parameters for ``GuardStateMachine``."""

    mode: GuardMode = GuardMode.INTRUDER_GUARD
    streak_limit: int = 2
    shoulder_surf_streak: int = 1
    owner_grace: float = 5.0
    walk_away_seconds: float = 30.0
    lock_cooldown: float = 15.0
    camera_error_threshold: int = 10

    def __post_init__(self) -> None:
        if not isinstance(self.mode, GuardMode):
            raise ValueError(f"mode must be a GuardMode, got {self.mode!r}")
        _validate_positive_int("streak_limit", self.streak_limit, minimum=1)
        _validate_positive_int("shoulder_surf_streak", self.shoulder_surf_streak, minimum=1)
        _validate_finite_float("owner_grace", self.owner_grace, minimum=0.0)
        _validate_finite_float(
            "walk_away_seconds", self.walk_away_seconds, minimum=0.0, exclusive=True
        )
        _validate_finite_float("lock_cooldown", self.lock_cooldown, minimum=0.0)
        _validate_positive_int("camera_error_threshold", self.camera_error_threshold, minimum=1)


StateChangeCallback = Callable[[EngineState, EngineState, str], None]
CameraErrorCallback = Callable[[int, str], None]


class GuardStateMachine:
    """Deterministic 3-mode security state machine with explicit clock injection."""

    def __init__(
        self,
        config: StateMachineConfig | None = None,
        *,
        on_state_change: StateChangeCallback | None = None,
        on_camera_error: CameraErrorCallback | None = None,
    ) -> None:
        self._config: StateMachineConfig = config or StateMachineConfig()
        self._on_state_change = on_state_change
        self._on_camera_error = on_camera_error

        self._state: EngineState = EngineState.DISARMED
        self._armed_at: float | None = None
        self._mode_changed_at: float | None = None
        self._last_owner_seen: float | None = None
        self._last_lock_time: float | None = None
        self._prev_lock_time: float | None = None
        self._unknown_streak: int = 0
        self._camera_error_count: int = 0

    @property
    def config(self) -> StateMachineConfig:
        return self._config

    @property
    def state(self) -> EngineState:
        return self._state

    @property
    def mode(self) -> GuardMode:
        return self._config.mode

    @property
    def unknown_streak(self) -> int:
        return self._unknown_streak

    @property
    def camera_error_count(self) -> int:
        return self._camera_error_count

    @property
    def armed_at(self) -> float | None:
        return self._armed_at

    @property
    def last_owner_seen(self) -> float | None:
        return self._last_owner_seen

    @property
    def last_lock_time(self) -> float | None:
        return self._last_lock_time

    def _set_state(self, new_state: EngineState, reason: str) -> None:
        old_state = self._state
        if old_state == new_state:
            return
        self._state = new_state
        if self._on_state_change is not None:
            self._on_state_change(old_state, new_state, reason)

    def _is_in_cooldown(self, now: float) -> bool:
        if self._last_lock_time is None:
            return False
        return (now - self._last_lock_time) < self._config.lock_cooldown

    def _is_owner_recently_seen(self, now: float) -> bool:
        if self._last_owner_seen is None:
            return False
        return (now - self._last_owner_seen) < self._config.owner_grace

    def _record_lock_emitted(self, now: float) -> None:
        self._prev_lock_time = self._last_lock_time
        self._last_lock_time = now
        self._unknown_streak = 0

    def arm(self, now: float) -> StateTransition:
        """Transition into ARMED state and start absence/streak timers freshly."""
        self._armed_at = now
        self._mode_changed_at = now
        self._last_owner_seen = None
        self._unknown_streak = 0
        self._camera_error_count = 0
        self._set_state(EngineState.ARMED, "armed")
        return StateTransition(state=self._state, message="Guard armed.")

    def disarm(self, now: float) -> StateTransition:
        """Transition into DISARMED state and clear active counters."""
        _ = now
        self._unknown_streak = 0
        self._camera_error_count = 0
        self._armed_at = None
        self._mode_changed_at = None
        self._last_owner_seen = None
        self._set_state(EngineState.DISARMED, "disarmed")
        return StateTransition(state=self._state, message="Guard disarmed.")

    def set_mode(self, mode: GuardMode, now: float) -> StateTransition:
        """Switch guard mode without disarming; resets streak and walk-away reference."""
        if not isinstance(mode, GuardMode):
            raise ValueError(f"mode must be a GuardMode, got {mode!r}")
        self._config = replace(self._config, mode=mode)
        self._unknown_streak = 0
        if self._state in (EngineState.ARMED, EngineState.CAMERA_ERROR):
            self._mode_changed_at = now
        return StateTransition(
            state=self._state,
            unknown_streak=self._unknown_streak,
            camera_error_count=self._camera_error_count,
            message=f"Mode set to {mode.value}.",
        )

    def update_config(self, config: StateMachineConfig, now: float) -> None:
        """Apply updated configuration parameters while preserving live arm state."""
        mode_changed = config.mode != self._config.mode
        self._config = config
        if mode_changed:
            self._unknown_streak = 0
            if self._state in (EngineState.ARMED, EngineState.CAMERA_ERROR):
                self._mode_changed_at = now

    def cancel_pending_lock(self, now: float, *, owner_recognized: bool = False) -> None:
        """Roll back lock cooldown if full-res confirmation cancelled the lock."""
        self._last_lock_time = self._prev_lock_time
        self._prev_lock_time = None
        self._unknown_streak = 0
        if owner_recognized:
            self._last_owner_seen = now

    def reset_timers_after_unlock(self, now: float) -> None:
        """Refresh absence/streak timers when resuming monitoring after screen unlock."""
        self._unknown_streak = 0
        self._camera_error_count = 0
        if self._state != EngineState.DISARMED:
            self._armed_at = now
            self._mode_changed_at = now
            self._last_owner_seen = None
            if self._state == EngineState.CAMERA_ERROR:
                self._set_state(EngineState.ARMED, "camera_recovered")

    def record_camera_error(self, now: float, error: str = "Camera read failed") -> StateTransition:
        """Record a failed camera read; enter CAMERA_ERROR after consecutive threshold."""
        _ = now
        if self._state == EngineState.DISARMED:
            return StateTransition(
                state=EngineState.DISARMED,
                message="Ignored camera error while disarmed.",
            )

        self._unknown_streak = 0
        self._camera_error_count += 1

        if self._camera_error_count >= self._config.camera_error_threshold:
            entering_error = self._state != EngineState.CAMERA_ERROR
            self._set_state(EngineState.CAMERA_ERROR, error)
            if entering_error and self._on_camera_error is not None:
                self._on_camera_error(self._camera_error_count, error)
            return StateTransition(
                state=self._state,
                camera_error_count=self._camera_error_count,
                message=error,
            )

        return StateTransition(
            state=self._state,
            camera_error_count=self._camera_error_count,
            message=(
                f"Camera read failure {self._camera_error_count}/"
                f"{self._config.camera_error_threshold}: {error}"
            ),
        )

    def evaluate(self, observation: FrameObservation, now: float) -> StateTransition:
        """Evaluate a frame observation at timestamp ``now`` and return any lock action."""
        if self._state == EngineState.DISARMED:
            return StateTransition(state=EngineState.DISARMED, message="Disarmed.")

        # A valid frame recovered the camera from CAMERA_ERROR.
        self._camera_error_count = 0
        if self._state == EngineState.CAMERA_ERROR:
            self._armed_at = now
            self._mode_changed_at = now
            self._last_owner_seen = None
            self._set_state(EngineState.ARMED, "camera_recovered")

        mode = self._config.mode
        if mode == GuardMode.INTRUDER_GUARD:
            return self._eval_intruder_guard(observation, now)
        if mode == GuardMode.SHOULDER_SURF:
            return self._eval_shoulder_surf(observation, now)
        if mode == GuardMode.WALK_AWAY:
            return self._eval_walk_away(observation, now)
        raise AssertionError(f"Unhandled mode: {mode!r}")  # pragma: no cover

    def _eval_intruder_guard(self, obs: FrameObservation, now: float) -> StateTransition:
        if obs.owner_present:
            self._last_owner_seen = now
            self._unknown_streak = 0
            msg = (
                "Owner present with guest — streak reset."
                if obs.unknown_present
                else "Owner present."
            )
            return StateTransition(state=self._state, unknown_streak=0, message=msg)

        if not obs.unknown_present:
            # No-face frames reset unknown streak and never lock in intruder_guard mode.
            self._unknown_streak = 0
            return StateTransition(state=self._state, unknown_streak=0, message="No face visible.")

        if self._is_owner_recently_seen(now):
            self._unknown_streak = 0
            return StateTransition(
                state=self._state,
                unknown_streak=0,
                grace_suppressed=True,
                message="Unknown face suppressed by owner grace window.",
            )

        self._unknown_streak += 1
        if self._unknown_streak >= self._config.streak_limit:
            if self._is_in_cooldown(now):
                self._unknown_streak = 0
                return StateTransition(
                    state=self._state,
                    unknown_streak=0,
                    cooldown_suppressed=True,
                    message="Intruder lock suppressed by cooldown.",
                )
            self._record_lock_emitted(now)
            return StateTransition(
                state=self._state,
                action=LockAction(
                    reason="intruder",
                    capture_snapshot=True,
                    send_alert=True,
                    requires_full_res_check=True,
                ),
                unknown_streak=0,
                message="Intruder detected — locking screen.",
            )

        return StateTransition(
            state=self._state,
            unknown_streak=self._unknown_streak,
            message=f"Unknown face streak {self._unknown_streak}/{self._config.streak_limit}.",
        )

    def _eval_shoulder_surf(self, obs: FrameObservation, now: float) -> StateTransition:
        if obs.owner_present:
            self._last_owner_seen = now

        if not obs.unknown_present:
            self._unknown_streak = 0
            msg = "Owner present." if obs.owner_present else "No face visible."
            return StateTransition(state=self._state, unknown_streak=0, message=msg)

        # Shoulder-surf mode locks on ANY unrecognized face even if owner is present
        # and bypasses owner_grace completely.
        self._unknown_streak += 1
        if self._unknown_streak >= self._config.shoulder_surf_streak:
            if self._is_in_cooldown(now):
                self._unknown_streak = 0
                return StateTransition(
                    state=self._state,
                    unknown_streak=0,
                    cooldown_suppressed=True,
                    message="Shoulder-surf lock suppressed by cooldown.",
                )
            self._record_lock_emitted(now)
            return StateTransition(
                state=self._state,
                action=LockAction(
                    reason="shoulder_surf",
                    capture_snapshot=True,
                    send_alert=True,
                    requires_full_res_check=True,
                ),
                unknown_streak=0,
                message="Unrecognized face detected (shoulder-surf) — locking screen.",
            )

        return StateTransition(
            state=self._state,
            unknown_streak=self._unknown_streak,
            message=(
                f"Shoulder-surf streak {self._unknown_streak}/{self._config.shoulder_surf_streak}."
            ),
        )

    def _eval_walk_away(self, obs: FrameObservation, now: float) -> StateTransition:
        if obs.owner_present:
            self._last_owner_seen = now
            self._unknown_streak = 0
            return StateTransition(
                state=self._state,
                unknown_streak=0,
                absence_seconds=0.0,
                message="Owner present.",
            )

        ref_candidates = [t for t in (self._armed_at, self._mode_changed_at) if t is not None]
        base_ref = max(ref_candidates) if ref_candidates else now
        if self._last_owner_seen is not None and self._last_owner_seen >= base_ref:
            absence_ref = self._last_owner_seen
        else:
            absence_ref = base_ref
        absence_seconds = max(0.0, now - absence_ref)

        grace_suppressed = False
        cooldown_suppressed = False

        # If an unknown face appears while owner is absent, still catch the intruder
        # with snapshot + alert (takes priority over a silent walk-away lock).
        if obs.unknown_present:
            if self._is_owner_recently_seen(now):
                self._unknown_streak = 0
                grace_suppressed = True
            else:
                self._unknown_streak += 1
                if self._unknown_streak >= self._config.streak_limit:
                    if self._is_in_cooldown(now):
                        self._unknown_streak = 0
                        cooldown_suppressed = True
                    else:
                        self._record_lock_emitted(now)
                        return StateTransition(
                            state=self._state,
                            action=LockAction(
                                reason="intruder",
                                capture_snapshot=True,
                                send_alert=True,
                                requires_full_res_check=True,
                            ),
                            unknown_streak=0,
                            absence_seconds=absence_seconds,
                            message="Intruder detected during walk-away mode — locking screen.",
                        )
        else:
            self._unknown_streak = 0

        if absence_seconds >= self._config.walk_away_seconds:
            if self._is_in_cooldown(now):
                self._unknown_streak = 0
                return StateTransition(
                    state=self._state,
                    unknown_streak=0,
                    cooldown_suppressed=True,
                    absence_seconds=absence_seconds,
                    message="Walk-away lock suppressed by cooldown.",
                )
            self._record_lock_emitted(now)
            return StateTransition(
                state=self._state,
                action=LockAction(
                    reason="walk_away",
                    capture_snapshot=False,
                    send_alert=False,
                    requires_full_res_check=False,
                ),
                unknown_streak=0,
                absence_seconds=absence_seconds,
                message=f"Owner absent for {absence_seconds:.1f}s — walk-away auto-lock.",
            )

        return StateTransition(
            state=self._state,
            unknown_streak=self._unknown_streak,
            grace_suppressed=grace_suppressed,
            cooldown_suppressed=cooldown_suppressed,
            absence_seconds=absence_seconds,
            message=f"Owner absent {absence_seconds:.1f}s/{self._config.walk_away_seconds:.1f}s.",
        )
