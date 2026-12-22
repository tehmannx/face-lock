"""Unit tests for safe multi-camera enumeration without double-opening active devices."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from face_lock.camera import (
    _default_capture_backend,
    _windows_directshow_names,
    list_cameras,
    open_camera,
)


class _ProbeCapture:
    def __init__(
        self,
        *,
        opened: bool = True,
        width: float = 0.0,
        height: float = 0.0,
        frame_shape: tuple[int, int, int] | None = None,
        fail_get: bool = False,
    ) -> None:
        self._opened = opened
        self._width = width
        self._height = height
        self._frame_shape = frame_shape
        self._fail_get = fail_get
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop_id: int) -> float:
        if self._fail_get:
            raise RuntimeError("driver prop error")
        if prop_id == 3:
            return self._width
        if prop_id == 4:
            return self._height
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._frame_shape is None:
            return False, None
        return True, np.zeros(self._frame_shape, dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def test_list_cameras_detects_multiple_skips_active_and_releases_all(tmp_path: Path) -> None:
    probed_indices: list[int] = []
    created_caps: list[_ProbeCapture] = []

    def fake_opener(index: int) -> _ProbeCapture:
        probed_indices.append(index)
        if index == 0:
            raise AssertionError("active_index 0 must NEVER be re-opened during enumeration")
        if index == 1:
            cap = _ProbeCapture(opened=True, width=1920.0, height=1080.0)
        elif index == 2:
            # Exercises fallback resolution probing via cap.read() when cap.get returns 0.
            cap = _ProbeCapture(opened=True, width=0.0, height=0.0, frame_shape=(480, 640, 3))
        else:
            cap = _ProbeCapture(opened=False)
        created_caps.append(cap)
        return cap

    # Simulate Linux V4L2 sysfs device names for video0 and video1 (video2 has no sysfs name).
    (tmp_path / "video0").mkdir()
    (tmp_path / "video0" / "name").write_text("Integrated HD Webcam\n", encoding="utf-8")
    (tmp_path / "video1").mkdir()
    (tmp_path / "video1" / "name").write_text("Logitech C920 Pro\n", encoding="utf-8")

    cameras = list_cameras(
        max_index=6,
        active_index=0,
        active_resolution=(1280, 720),
        opener=fake_opener,
        platform_name="linux",
        sysfs_root=tmp_path,
    )

    assert cameras == [
        {
            "index": 0,
            "name": "Integrated HD Webcam (1280×720)",
            "width": 1280,
            "height": 720,
        },
        {
            "index": 1,
            "name": "Logitech C920 Pro (1920×1080)",
            "width": 1920,
            "height": 1080,
        },
        {
            "index": 2,
            "name": "Camera 3 (640×480)",
            "width": 640,
            "height": 480,
        },
    ]

    # Stopped early after 2 consecutive misses at index 3 and 4 (never probed index 5!).
    assert probed_indices == [1, 2, 3, 4]
    assert all(cap.released for cap in created_caps)


def test_list_cameras_stops_early_after_two_consecutive_misses_from_index_two() -> None:
    probed: list[int] = []
    caps: list[_ProbeCapture] = []

    def fake_opener(index: int) -> _ProbeCapture:
        probed.append(index)
        cap = _ProbeCapture(opened=(index == 0), width=640.0, height=480.0)
        caps.append(cap)
        return cap

    cameras = list_cameras(max_index=6, opener=fake_opener, platform_name="win32")

    assert cameras == [
        {"index": 0, "name": "Camera 1 (640×480)", "width": 640, "height": 480}
    ]
    # Index 0 hit, index 1 miss (1), index 2 miss (2 consecutive & index >= 2 -> stop!).
    assert probed == [0, 1, 2]
    assert all(cap.released for cap in caps)


def test_list_cameras_releases_handle_on_exception_and_includes_high_active_index() -> None:
    caps: list[_ProbeCapture] = []

    def fake_opener(index: int) -> Any:
        if index == 0:
            cap = _ProbeCapture(opened=True, fail_get=True)
            caps.append(cap)
            return cap
        cap = _ProbeCapture(opened=False)
        caps.append(cap)
        return cap

    cameras = list_cameras(
        max_index=4,
        active_index=7,
        active_resolution=(1280, 720),
        opener=fake_opener,
        platform_name="darwin",
    )

    assert [c["index"] for c in cameras] == [0, 7]
    assert cameras[0] == {"index": 0, "name": "Camera 1", "width": None, "height": None}
    assert cameras[1] == {
        "index": 7,
        "name": "Camera 8 (1280×720)",
        "width": 1280,
        "height": 720,
    }
    assert all(cap.released for cap in caps)


def test_default_capture_backend_prefers_dshow_on_windows_and_cap_any_on_linux() -> None:
    fake_cv2 = SimpleNamespace(CAP_ANY=0, CAP_DSHOW=700)

    assert _default_capture_backend(fake_cv2, platform_name="win32") == 700
    assert _default_capture_backend(fake_cv2, platform_name="linux") == 0
    assert _default_capture_backend(fake_cv2, platform_name="darwin") == 0

    # If CAP_DSHOW is absent on a stripped build, falls back cleanly to CAP_ANY.
    no_dshow_cv2 = SimpleNamespace(CAP_ANY=0)
    assert _default_capture_backend(no_dshow_cv2, platform_name="win32") == 0


def test_open_camera_windows_dshow_fallback_and_no_msmf_during_list_cameras() -> None:
    calls: list[tuple[int, int | None]] = []
    caps: list[_ProbeCapture] = []

    def fake_video_capture(idx: int, backend: int | None = None) -> _ProbeCapture:
        calls.append((idx, backend))
        # Simulate idx=0 failing DirectShow but opening via CAP_ANY, while idx=1 opens DirectShow.
        if idx == 0 and backend == 700:
            cap = _ProbeCapture(opened=False)
        elif idx == 0 and backend == 0:
            cap = _ProbeCapture(opened=True, width=640.0, height=480.0)
        elif idx == 1 and backend == 700:
            cap = _ProbeCapture(opened=True, width=1280.0, height=720.0)
        else:
            cap = _ProbeCapture(opened=False)
        caps.append(cap)
        return cap

    fake_cv2 = SimpleNamespace(CAP_ANY=0, CAP_DSHOW=700, VideoCapture=fake_video_capture)

    # Runtime open_camera() tries CAP_DSHOW first, releases failed handle, and
    # falls back once to CAP_ANY.
    cap0 = open_camera(0, cv2_module=fake_cv2, platform_name="win32")
    assert cap0.isOpened() is True
    assert calls == [(0, 700), (0, 0)]
    assert caps[0].released is True

    # list_cameras() probes strictly with CAP_DSHOW (allow_fallback=False) -> NEVER touches CAP_ANY!
    calls.clear()
    caps.clear()
    found = list_cameras(max_index=4, platform_name="win32", cv2_module=fake_cv2)
    assert found == [{"index": 1, "name": "Camera 2 (1280×720)", "width": 1280, "height": 720}]
    assert all(backend == 700 for _, backend in calls)
    assert all(cap.released for cap in caps)


def test_list_cameras_silences_and_restores_opencv_log_level_and_handles_missing_logging() -> None:
    current_level = [3]  # e.g. LOG_LEVEL_WARNING
    seen_levels_during_probe: list[int] = []

    def get_level() -> int:
        return current_level[0]

    def set_level(level: int) -> None:
        current_level[0] = level

    fake_cv2_with_logging = SimpleNamespace(
        CAP_ANY=0,
        CAP_DSHOW=700,
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_SILENT=0,
                getLogLevel=get_level,
                setLogLevel=set_level,
            )
        ),
    )

    def probe_opener(idx: int) -> _ProbeCapture:
        seen_levels_during_probe.append(current_level[0])
        return _ProbeCapture(opened=(idx == 0), width=640.0, height=480.0)

    cams = list_cameras(
        max_index=3,
        opener=probe_opener,
        platform_name="linux",
        cv2_module=fake_cv2_with_logging,
    )
    assert len(cams) == 1
    assert seen_levels_during_probe and all(lvl == 0 for lvl in seen_levels_during_probe)
    # Original OpenCV log level MUST be restored after enumeration!
    assert current_level[0] == 3

    # Also verify graceful behavior when cv2.utils.logging does not exist at all.
    fake_cv2_without_logging = SimpleNamespace(CAP_ANY=0)
    cams2 = list_cameras(
        max_index=3,
        opener=lambda idx: _ProbeCapture(opened=(idx == 0), width=640.0, height=480.0),
        platform_name="linux",
        cv2_module=fake_cv2_without_logging,
    )
    assert len(cams2) == 1


def test_windows_directshow_names_normalizes_dshow_offsets_and_sanitizes() -> None:
    seen_backends: list[int] = []
    fake_cv2 = SimpleNamespace(CAP_DSHOW=700)
    long_name = "UltraWide Studio Webcam " + ("X" * 90)

    def fake_enumerator(backend: int) -> list[Any]:
        seen_backends.append(backend)
        return [
            SimpleNamespace(index=700, name="  HD Pro\x00 Webcam\r\nC920\x07  "),
            SimpleNamespace(index=701, name="HP FHD Camera\t\n"),
            SimpleNamespace(index=2, name=long_name),
            SimpleNamespace(index=-1, name="Negative Ignored"),
            SimpleNamespace(index=True, name="Bool Ignored"),
            SimpleNamespace(index=703, name="\x00\x01\x1f   "),
        ]

    names = _windows_directshow_names(enumerator=fake_enumerator, cv2_module=fake_cv2)

    assert seen_backends == [700]
    assert names == {
        0: "HD Pro Webcam C920",
        1: "HP FHD Camera",
        2: long_name[:80],
    }


def test_windows_directshow_names_graceful_fallback_on_missing_or_error(
    monkeypatch: Any,
) -> None:
    fake_cv2 = SimpleNamespace(CAP_DSHOW=700)

    # Enumerator raises -> returns empty dict cleanly.
    def broken_enumerator(_backend: int) -> Any:
        raise RuntimeError("DirectShow COM init failed")

    assert _windows_directshow_names(enumerator=broken_enumerator, cv2_module=fake_cv2) == {}

    # Missing cv2_enumerate_cameras package -> returns empty dict cleanly.
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cv2_enumerate_cameras":
            raise ImportError("No module named 'cv2_enumerate_cameras'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert _windows_directshow_names(cv2_module=fake_cv2) == {}


def test_list_cameras_applies_windows_hardware_names_to_active_and_probed() -> None:
    fake_cv2 = SimpleNamespace(CAP_ANY=0, CAP_DSHOW=700)
    caps: list[_ProbeCapture] = []

    def fake_opener(index: int) -> _ProbeCapture:
        if index == 0:
            raise AssertionError("active_index 0 must not be re-opened")
        if index == 1:
            cap = _ProbeCapture(opened=True, width=1280.0, height=720.0)
        elif index == 2:
            # No entry in DirectShow name map -> must fall back to "Camera 3 (640×480)".
            cap = _ProbeCapture(opened=True, width=640.0, height=480.0)
        else:
            cap = _ProbeCapture(opened=False)
        caps.append(cap)
        return cap

    def fake_enumerator(backend: int) -> list[Any]:
        assert backend == 700
        return [
            SimpleNamespace(index=700, name="HD Pro Webcam C920"),
            SimpleNamespace(index=701, name="HP FHD Camera"),
        ]

    cameras = list_cameras(
        max_index=6,
        active_index=0,
        active_resolution=(640, 480),
        opener=fake_opener,
        platform_name="win32",
        cv2_module=fake_cv2,
        windows_enumerator=fake_enumerator,
    )

    assert cameras == [
        {
            "index": 0,
            "name": "HD Pro Webcam C920 (640×480)",
            "width": 640,
            "height": 480,
        },
        {
            "index": 1,
            "name": "HP FHD Camera (1280×720)",
            "width": 1280,
            "height": 720,
        },
        {
            "index": 2,
            "name": "Camera 3 (640×480)",
            "width": 640,
            "height": 480,
        },
    ]
    assert all(cap.released for cap in caps)
