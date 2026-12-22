"""Safe biometric encoding storage using NumPy ``.npz`` (``allow_pickle=False``).

Never imports or invokes ``pickle``. Legacy ``~/.faceguard_encodings.pkl`` files
are detected solely by path existence so users receive a clear re-enrollment
migration notice without ever deserializing untrusted pickle bytes.
"""

from __future__ import annotations

import io
import os
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from face_lock.config import (
    DEFAULT_ENCODINGS_PATH,
    LEGACY_ENCODINGS_PATH,
    atomic_write_bytes,
)

ENCODING_DIM = 128
NPZ_ARRAY_KEY = "encodings"


class BiometricStorageError(ValueError):
    """Base error raised when biometric encodings are missing, legacy, or invalid."""


class EnrollmentNotFoundError(BiometricStorageError):
    """Raised when no enrolled ``.npz`` encoding file exists."""


class LegacyEnrollmentError(BiometricStorageError):
    """Raised when only a legacy ``.pkl`` file exists and re-enrollment is required."""


def validate_encodings_array(encodings: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    """Strictly validate face encodings as a finite 2D float array of shape ``(N, 128)``."""
    if isinstance(encodings, np.ndarray):
        arr = encodings
    else:
        if not isinstance(encodings, Sequence) or isinstance(encodings, (str, bytes, bytearray)):
            raise BiometricStorageError(
                "Encodings must be a 2D array or sequence of 128-d vectors."
            )
        if len(encodings) == 0:
            raise BiometricStorageError("At least one face encoding is required (got 0).")
        items: list[np.ndarray] = []
        for idx, item in enumerate(encodings):
            vec = np.asarray(item)
            if not np.issubdtype(vec.dtype, np.floating):
                raise BiometricStorageError(
                    f"Encoding #{idx} must have a floating-point dtype, got {vec.dtype}."
                )
            if vec.shape != (ENCODING_DIM,):
                raise BiometricStorageError(
                    f"Encoding #{idx} must have shape ({ENCODING_DIM},), got {vec.shape}."
                )
            items.append(vec.astype(np.float64, copy=False))
        arr = np.stack(items, axis=0)

    if not np.issubdtype(arr.dtype, np.floating):
        raise BiometricStorageError(
            f"Encodings array must have a floating-point dtype, got {arr.dtype}."
        )
    if arr.ndim != 2:
        raise BiometricStorageError(
            f"Encodings array must be 2-dimensional with shape (N, {ENCODING_DIM}), "
            f"got ndim={arr.ndim}."
        )
    if arr.shape[0] < 1 or arr.shape[1] != ENCODING_DIM:
        raise BiometricStorageError(
            f"Encodings array must have shape (N, {ENCODING_DIM}) with N >= 1, got {arr.shape}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise BiometricStorageError("Encodings array contains NaN or infinite values.")

    return np.asarray(arr, dtype=np.float64)


def has_legacy_encodings(legacy_path: Path = LEGACY_ENCODINGS_PATH) -> bool:
    """Return True if a legacy pickle enrollment file exists on disk (never reads it)."""
    return legacy_path.exists()


def save_encodings(
    encodings: np.ndarray | Sequence[np.ndarray],
    path: Path = DEFAULT_ENCODINGS_PATH,
) -> Path:
    """Validate and atomically save face encodings to ``.npz`` with ``0o600`` POSIX perms."""
    arr = validate_encodings_array(encodings)
    buffer = io.BytesIO()
    np.savez(buffer, **{NPZ_ARRAY_KEY: arr})
    atomic_write_bytes(path, buffer.getvalue())
    return path


def load_encodings(
    path: Path = DEFAULT_ENCODINGS_PATH,
    *,
    legacy_path: Path | None = LEGACY_ENCODINGS_PATH,
) -> np.ndarray:
    """Safely load and validate face encodings from ``path`` with ``allow_pickle=False``."""
    if not path.exists():
        if legacy_path is not None and legacy_path.exists():
            raise LegacyEnrollmentError(
                f"Legacy pickle enrollment detected at {legacy_path}, which FaceLock will not "
                f"auto-load for security reasons. Please re-enroll to create a safe .npz file "
                f"at {path} by running: face-lock --enroll"
            )
        raise EnrollmentNotFoundError(
            f"No enrollment found at {path}. Run `face-lock --enroll` first."
        )

    if not path.is_file():
        raise BiometricStorageError(f"Biometric storage path is not a regular file: {path}")

    try:
        loaded = np.load(path, allow_pickle=False)
        if not hasattr(loaded, "files"):
            raise BiometricStorageError(
                f"Biometric storage file {path} must be a .npz archive, not a raw .npy array."
            )
        with loaded as archive:
            if NPZ_ARRAY_KEY not in archive.files:
                raise BiometricStorageError(
                    f"Biometric storage file {path} is missing required '{NPZ_ARRAY_KEY}' dataset."
                )
            raw = archive[NPZ_ARRAY_KEY]
    except BiometricStorageError:
        raise
    except (
        OSError,
        ValueError,
        zipfile.BadZipFile,
        EOFError,
        zlib.error,
        NotImplementedError,
    ) as exc:
        raise BiometricStorageError(
            f"Refusing to load malformed or tampered biometric file {path}: {exc}"
        ) from exc

    return validate_encodings_array(raw)


def delete_encodings(path: Path = DEFAULT_ENCODINGS_PATH) -> bool:
    """Delete the saved ``.npz`` encodings file if it exists. Returns True if removed."""
    if path.is_dir():
        raise BiometricStorageError(f"Biometric storage path is a directory: {path}")
    try:
        os.unlink(path)
    except FileNotFoundError:
        return False
    return True
