"""Unit tests for safe NumPy .npz biometric storage and legacy .pkl guard."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
import pytest

from face_lock import storage
from face_lock.storage import (
    BiometricStorageError,
    EnrollmentNotFoundError,
    LegacyEnrollmentError,
    delete_encodings,
    load_encodings,
    save_encodings,
)


def _sample_encodings(n: int = 3) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.standard_normal((n, 128)).astype(np.float64)


class _ExploitPayload:
    """Object whose unpickling flips a class-level flag if allow_pickle is ever True."""

    executed = False

    def __reduce__(self):
        return (_mark_exploit_executed, ())


def _mark_exploit_executed() -> int:
    _ExploitPayload.executed = True
    return 1


def test_npz_round_trip_and_posix_permissions(tmp_path: Path) -> None:
    npz_path = tmp_path / "subdir" / "encodings.npz"
    original = _sample_encodings(4)

    saved = save_encodings(original, path=npz_path)
    assert saved == npz_path
    assert npz_path.is_file()

    # No stray temp files left in directory.
    assert [p.name for p in npz_path.parent.iterdir()] == ["encodings.npz"]

    if os.name == "posix":
        mode = stat.S_IMODE(npz_path.stat().st_mode)
        assert mode == 0o600

    loaded = load_encodings(npz_path, legacy_path=None)
    assert loaded.shape == (4, 128)
    assert loaded.dtype == np.float64
    np.testing.assert_allclose(loaded, original)


def test_save_encodings_accepts_sequence_of_1d_vectors(tmp_path: Path) -> None:
    npz_path = tmp_path / "encodings.npz"
    vectors = [np.ones(128, dtype=np.float32) * i for i in range(2)]

    save_encodings(vectors, path=npz_path)
    loaded = load_encodings(npz_path, legacy_path=None)
    assert loaded.shape == (2, 128)
    assert loaded.dtype == np.float64


def test_crafted_pickle_object_payload_rejected_without_execution(tmp_path: Path) -> None:
    _ExploitPayload.executed = False
    npz_path = tmp_path / "malicious.npz"

    # Craft an .npz archive containing a pickled object array.
    payload = np.empty((1, 128), dtype=object)
    payload[0, 0] = _ExploitPayload()
    np.savez(npz_path, encodings=payload)

    with pytest.raises(BiometricStorageError):
        load_encodings(npz_path, legacy_path=None)

    assert _ExploitPayload.executed is False


def test_raw_pickle_or_corrupt_bytes_rejected(tmp_path: Path) -> None:
    bad_path = tmp_path / "corrupt.npz"
    bad_path.write_bytes(b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00not_a_zip")

    with pytest.raises(BiometricStorageError):
        load_encodings(bad_path, legacy_path=None)


@pytest.mark.parametrize(
    "bad_array",
    [
        np.zeros((0, 128), dtype=np.float64),  # N == 0
        np.zeros((1, 64), dtype=np.float64),  # wrong feature dim
        np.zeros((128,), dtype=np.float64),  # 1D instead of 2D
        np.zeros((1, 1, 128), dtype=np.float64),  # 3D instead of 2D
        np.ones((2, 128), dtype=np.int64),  # non-floating dtype
        np.full((1, 128), np.nan, dtype=np.float64),  # NaN
        np.full((1, 128), np.inf, dtype=np.float64),  # +inf
        np.full((1, 128), -np.inf, dtype=np.float64),  # -inf
    ],
)
def test_invalid_shapes_dtypes_and_non_finite_values_rejected(
    tmp_path: Path, bad_array: np.ndarray
) -> None:
    npz_path = tmp_path / "invalid.npz"
    np.savez(npz_path, encodings=bad_array)

    with pytest.raises(BiometricStorageError):
        load_encodings(npz_path, legacy_path=None)

    with pytest.raises(BiometricStorageError):
        save_encodings(bad_array, path=tmp_path / "out.npz")


def test_missing_dataset_key_and_raw_npy_rejected(tmp_path: Path) -> None:
    wrong_key = tmp_path / "wrong_key.npz"
    np.savez(wrong_key, faces=_sample_encodings(1))
    with pytest.raises(BiometricStorageError):
        load_encodings(wrong_key, legacy_path=None)

    raw_npy = tmp_path / "raw.npy"
    np.save(raw_npy, _sample_encodings(1))
    with pytest.raises(BiometricStorageError):
        load_encodings(raw_npy, legacy_path=None)


def test_legacy_pkl_detected_without_unpickling(tmp_path: Path) -> None:
    _ExploitPayload.executed = False
    npz_path = tmp_path / "encodings.npz"
    legacy_pkl = tmp_path / ".faceguard_encodings.pkl"

    # Write a real pickled exploit to the legacy path; FaceLock must NEVER unpickle it.
    import pickle

    legacy_pkl.write_bytes(pickle.dumps(_ExploitPayload()))

    with pytest.raises(LegacyEnrollmentError, match="re-enroll"):
        load_encodings(npz_path, legacy_path=legacy_pkl)

    assert _ExploitPayload.executed is False


def test_missing_enrollment_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(EnrollmentNotFoundError):
        load_encodings(tmp_path / "missing.npz", legacy_path=tmp_path / "no_legacy.pkl")


def test_delete_encodings_and_no_pickle_import_in_storage(tmp_path: Path) -> None:
    npz_path = tmp_path / "encodings.npz"
    assert delete_encodings(npz_path) is False
    save_encodings(_sample_encodings(1), path=npz_path)
    assert delete_encodings(npz_path) is True
    assert not npz_path.exists()

    # Defense-in-depth: storage module must never import pickle.
    assert "pickle" not in storage.__dict__


def test_corrupted_compressed_npz_raises_biometric_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile
    import zlib

    npz_path = tmp_path / "compressed.npz"
    np.savez_compressed(npz_path, encodings=_sample_encodings(2))

    # Corrupt compressed deflate payload bytes inside the zip entry while keeping zip structure.
    raw = bytearray(npz_path.read_bytes())
    with zipfile.ZipFile(npz_path, "r") as zf:
        info = zf.getinfo("encodings.npy")
        local_name_len = int.from_bytes(
            raw[info.header_offset + 26 : info.header_offset + 28], "little"
        )
        local_extra_len = int.from_bytes(
            raw[info.header_offset + 28 : info.header_offset + 30], "little"
        )
        data_offset = info.header_offset + 30 + local_name_len + local_extra_len
        comp_size = info.compress_size
    corrupted = tmp_path / "corrupted_zlib.npz"
    mid = data_offset + comp_size // 2
    for idx in range(mid, min(mid + 32, data_offset + comp_size)):
        raw[idx] ^= 0xFF
    corrupted.write_bytes(bytes(raw))

    with pytest.raises(BiometricStorageError):
        load_encodings(corrupted, legacy_path=None)

    # Also verify explicit zlib.error and NotImplementedError during extraction are caught.
    class _FailingArchive:
        files = ["encodings"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __getitem__(self, key):
            raise zlib.error("Error -3 while decompressing data: invalid stored block lengths")

    monkeypatch.setattr(storage.np, "load", lambda *a, **k: _FailingArchive())
    with pytest.raises(BiometricStorageError):
        load_encodings(npz_path, legacy_path=None)

    class _UnsupportedCompressionArchive(_FailingArchive):
        def __getitem__(self, key):
            raise NotImplementedError("compression type 99")

    monkeypatch.setattr(storage.np, "load", lambda *a, **k: _UnsupportedCompressionArchive())
    with pytest.raises(BiometricStorageError):
        load_encodings(npz_path, legacy_path=None)


def test_delete_encodings_rejects_directory(tmp_path: Path) -> None:
    """QA-005: delete_encodings must raise BiometricStorageError if path is a directory."""
    target_dir = tmp_path / "not_a_file"
    target_dir.mkdir()
    with pytest.raises(BiometricStorageError, match="directory"):
        delete_encodings(target_dir)
