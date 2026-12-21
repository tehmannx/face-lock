"""Bounded intruder snapshot storage with collision-free timestamps and ``0o600`` perms."""

from __future__ import annotations

import contextlib
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from face_lock.config import DEFAULT_SNAPSHOTS_DIR, ensure_private_dir

SNAPSHOT_PREFIX = "intruder_"
SNAPSHOT_SUFFIX = ".jpg"
DEFAULT_MAX_SNAPSHOTS = 50


def _encode_frame_jpeg(frame: np.ndarray, quality: int = 90) -> bytes:
    """Encode a BGR NumPy frame as JPEG bytes using OpenCV."""
    import cv2

    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode snapshot frame as JPEG.")
    return encoded.tobytes()


class SnapshotStore:
    """Manages intruder JPEG snapshots with automatic FIFO pruning and POSIX ``0o600`` perms."""

    def __init__(
        self,
        directory: Path = DEFAULT_SNAPSHOTS_DIR,
        *,
        max_snapshots: int = DEFAULT_MAX_SNAPSHOTS,
        jpeg_quality: int = 90,
    ) -> None:
        if (
            isinstance(max_snapshots, bool)
            or not isinstance(max_snapshots, int)
            or max_snapshots < 1
        ):
            raise ValueError(f"max_snapshots must be an integer >= 1, got {max_snapshots!r}")
        if (
            isinstance(jpeg_quality, bool)
            or not isinstance(jpeg_quality, int)
            or not (1 <= jpeg_quality <= 100)
        ):
            raise ValueError(f"jpeg_quality must be between 1 and 100, got {jpeg_quality!r}")
        self._directory = Path(directory)
        self._max_snapshots = max_snapshots
        self._jpeg_quality = jpeg_quality

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def max_snapshots(self) -> int:
        return self._max_snapshots

    def _create_unique_file(self, jpeg_bytes: bytes, timestamp: datetime) -> Path:
        """Atomically create a collision-free ``0o600`` JPEG file in ``self._directory``."""
        ensure_private_dir(self._directory)
        base_stamp = timestamp.strftime("%Y%m%d_%H%M%S_%f")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL

        for counter in range(1000):
            if counter == 0:
                filename = f"{SNAPSHOT_PREFIX}{base_stamp}{SNAPSHOT_SUFFIX}"
            else:
                filename = f"{SNAPSHOT_PREFIX}{base_stamp}_{counter:03d}{SNAPSHOT_SUFFIX}"
            candidate = self._directory / filename
            try:
                fd = os.open(candidate, flags, 0o600)
            except FileExistsError:
                continue

            try:
                with os.fdopen(fd, "wb") as handle:
                    fd = -1
                    handle.write(jpeg_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                if os.name == "posix":
                    os.chmod(candidate, 0o600)
                return candidate
            except BaseException:
                if fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                with contextlib.suppress(OSError):
                    candidate.unlink(missing_ok=True)
                raise

        raise RuntimeError(
            f"Unable to allocate unique snapshot filename for timestamp {base_stamp}."
        )

    def save_jpeg_bytes(self, jpeg_bytes: bytes, *, now: datetime | None = None) -> Path:
        """Persist raw JPEG bytes as a collision-free snapshot and prune oldest excess files."""
        if not jpeg_bytes:
            raise ValueError("Snapshot JPEG payload must not be empty.")
        timestamp = now if now is not None else datetime.now()
        saved_path = self._create_unique_file(jpeg_bytes, timestamp)
        self.prune()
        return saved_path

    def save_frame(
        self,
        frame: np.ndarray,
        *,
        now: datetime | None = None,
        encoder: Any = None,
    ) -> Path:
        """Encode ``frame`` as JPEG, write it securely, and prune excess snapshots."""
        encode_fn = _encode_frame_jpeg if encoder is None else encoder
        jpeg_bytes = encode_fn(frame, self._jpeg_quality) if encoder is None else encode_fn(frame)
        return self.save_jpeg_bytes(jpeg_bytes, now=now)

    def list_snapshots(self) -> list[Path]:
        """List stored intruder snapshots ordered oldest-to-newest by filename timestamp."""
        if not self._directory.is_dir():
            return []
        files = [
            entry
            for entry in self._directory.iterdir()
            if entry.is_file()
            and entry.name.startswith(SNAPSHOT_PREFIX)
            and entry.name.endswith(SNAPSHOT_SUFFIX)
        ]
        files.sort(key=lambda p: p.name)
        return files

    def prune(self) -> list[Path]:
        """Remove oldest snapshots in FIFO order until at most ``max_snapshots`` remain."""
        snapshots = self.list_snapshots()
        excess = len(snapshots) - self._max_snapshots
        if excess <= 0:
            return []
        removed: list[Path] = []
        for old_path in snapshots[:excess]:
            try:
                old_path.unlink()
                removed.append(old_path)
            except FileNotFoundError:
                continue
        return removed
