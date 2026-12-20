"""Unit tests for bounded intruder snapshot storage."""

from __future__ import annotations

import os
import re
import stat
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from face_lock.snapshots import SnapshotStore


def test_snapshot_filename_format_and_posix_perms(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path / "snaps", max_snapshots=10)
    ts = datetime(2026, 5, 1, 14, 30, 59, 123456)

    saved = store.save_jpeg_bytes(b"\xff\xd8\xff\xd9", now=ts)
    assert saved.name == "intruder_20260501_143059_123456.jpg"
    assert saved.read_bytes() == b"\xff\xd8\xff\xd9"

    if os.name == "posix":
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600


def test_collision_free_filenames_for_identical_timestamp(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path / "snaps", max_snapshots=10)
    same_ts = datetime(2026, 5, 1, 14, 30, 59, 500000)

    paths = [store.save_jpeg_bytes(f"jpg-{i}".encode(), now=same_ts) for i in range(5)]
    assert len({p.name for p in paths}) == 5
    for p in paths:
        assert re.match(r"^intruder_20260501_143059_500000(_\d{3})?\.jpg$", p.name)
        assert p.is_file()


def test_fifo_bounded_pruning_keeps_newest_snapshots(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path / "snaps", max_snapshots=3)
    base = datetime(2026, 5, 1, 12, 0, 0, 0)

    created: list[Path] = []
    for i in range(7):
        ts = base + timedelta(microseconds=i * 1000)
        created.append(store.save_jpeg_bytes(f"frame-{i}".encode(), now=ts))

    remaining = store.list_snapshots()
    assert len(remaining) == 3
    assert [p.name for p in remaining] == [p.name for p in created[-3:]]
    for old in created[:4]:
        assert not old.exists()


def test_save_frame_with_custom_encoder_and_invalid_bounds(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path / "snaps", max_snapshots=5)
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    saved = store.save_frame(frame, encoder=lambda _: b"\xff\xd8FAKE\xff\xd9")
    assert saved.is_file()
    assert saved.read_bytes() == b"\xff\xd8FAKE\xff\xd9"

    # Also verify default OpenCV JPEG encoder produces valid JPEG magic bytes.
    saved_cv2 = store.save_frame(frame)
    assert saved_cv2.read_bytes()[:2] == b"\xff\xd8"

    with pytest.raises(ValueError):
        SnapshotStore(tmp_path, max_snapshots=0)
    with pytest.raises(ValueError):
        store.save_jpeg_bytes(b"")
