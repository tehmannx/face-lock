"""FaceLock — local, privacy-first webcam screen locker."""

from __future__ import annotations

from face_lock._version import __version__
from face_lock.config import AppConfig, ConfigError, load_config, save_config
from face_lock.enrollment import (
    EnrollmentFrameResult,
    EnrollmentSession,
    EnrollmentStatus,
    validate_enrollment_frame,
)
from face_lock.lockers import (
    LockResult,
    ScreenLocker,
    UnsupportedPlatformError,
    get_screen_locker,
)
from face_lock.monitor import MonitorEngine, MonitorEvent, MonitorStatus
from face_lock.notifier import NotificationResult, TelegramNotifier, redact_token
from face_lock.recognizer import (
    DETECT_SCALE,
    AnalysisResult,
    FaceDetection,
    FaceEngineImportError,
    FaceRecognizer,
)
from face_lock.snapshots import SnapshotStore
from face_lock.state_machine import (
    EngineState,
    FrameObservation,
    GuardMode,
    GuardStateMachine,
    LockAction,
    StateMachineConfig,
    StateTransition,
)
from face_lock.storage import (
    BiometricStorageError,
    EnrollmentNotFoundError,
    LegacyEnrollmentError,
    delete_encodings,
    has_legacy_encodings,
    load_encodings,
    save_encodings,
)

__all__ = [
    "DETECT_SCALE",
    "AnalysisResult",
    "AppConfig",
    "BiometricStorageError",
    "ConfigError",
    "EngineState",
    "EnrollmentFrameResult",
    "EnrollmentNotFoundError",
    "EnrollmentSession",
    "EnrollmentStatus",
    "FaceDetection",
    "FaceEngineImportError",
    "FaceRecognizer",
    "FrameObservation",
    "GuardMode",
    "GuardStateMachine",
    "LegacyEnrollmentError",
    "LockAction",
    "LockResult",
    "MonitorEngine",
    "MonitorEvent",
    "MonitorStatus",
    "NotificationResult",
    "ScreenLocker",
    "SnapshotStore",
    "StateMachineConfig",
    "StateTransition",
    "TelegramNotifier",
    "UnsupportedPlatformError",
    "__version__",
    "delete_encodings",
    "get_screen_locker",
    "has_legacy_encodings",
    "load_config",
    "load_encodings",
    "redact_token",
    "save_config",
    "save_encodings",
    "validate_enrollment_frame",
]
