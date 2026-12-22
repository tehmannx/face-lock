"""Safe cross-platform camera opening and multi-camera enumeration helpers."""

from __future__ import annotations

import contextlib
import math
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

MAX_CAMERA_INDEX: int = 15
DEFAULT_MAX_PROBE_INDEX: int = 6

_CAP_PROP_FRAME_WIDTH: int = 3
_CAP_PROP_FRAME_HEIGHT: int = 4
_LINUX_V4L2_SYSFS: Path = Path("/sys/class/video4linux")


def _default_capture_backend(
    cv2_module: Any | None = None,
    *,
    platform_name: str | None = None,
) -> int:
    """Return the primary OpenCV capture backend for the current OS.

    On Windows, OpenCV's ``CAP_ANY`` resolves to ``CAP_MSMF``, which can stall
    for 70+ seconds on external USB webcams (e.g., Logitech C920). Selecting
    ``CAP_DSHOW`` consistently for both runtime capture and enumeration ensures
    fast (~1s) opens and strict 1:1 index parity.
    """
    mod = cv2_module
    if mod is None:
        import cv2 as mod  # type: ignore[no-redef]

    plat = sys.platform if platform_name is None else platform_name
    cap_any = int(getattr(mod, "CAP_ANY", 0))
    if plat == "win32":
        return int(getattr(mod, "CAP_DSHOW", cap_any))
    return cap_any


@contextlib.contextmanager
def _silence_opencv_logs(cv2_module: Any | None = None) -> Iterator[None]:
    """Temporarily silence noisy OpenCV C++ probe warnings, restoring previous level."""
    mod = cv2_module
    if mod is None:
        try:
            import cv2 as mod  # type: ignore[no-redef]
        except Exception:
            yield
            return

    utils = getattr(mod, "utils", None)
    cv_logging = getattr(utils, "logging", None)
    get_level = getattr(cv_logging, "getLogLevel", None)
    set_level = getattr(cv_logging, "setLogLevel", None)
    silent_level = getattr(cv_logging, "LOG_LEVEL_SILENT", None)

    if not (callable(get_level) and callable(set_level) and silent_level is not None):
        yield
        return

    prev_level: Any = None
    silenced = False
    try:
        prev_level = get_level()
        set_level(silent_level)
        silenced = True
    except Exception:
        silenced = False

    try:
        yield
    finally:
        if silenced and prev_level is not None:
            with contextlib.suppress(Exception):
                set_level(prev_level)


def open_camera(
    index: int,
    *,
    allow_fallback: bool = True,
    cv2_module: Any | None = None,
    platform_name: str | None = None,
) -> Any:
    """Open camera ``index`` with the canonical OpenCV capture backend for this OS.

    On Windows, opens with ``CAP_DSHOW`` first and (when ``allow_fallback=True``)
    falls back once to ``CAP_ANY`` if DirectShow cannot open the requested index.
    Probing during ``list_cameras()`` sets ``allow_fallback=False`` so slow MSMF
    devices or empty slots never stall enumeration.
    """
    mod = cv2_module
    if mod is None:
        import cv2 as mod  # type: ignore[no-redef]

    idx = int(index)
    plat = sys.platform if platform_name is None else platform_name
    cap_any = int(getattr(mod, "CAP_ANY", 0))
    backend = _default_capture_backend(mod, platform_name=plat)

    if backend != cap_any:
        cap = mod.VideoCapture(idx, backend)
        if allow_fallback and plat == "win32" and (cap is None or not cap.isOpened()):
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()
            return mod.VideoCapture(idx, cap_any)
        return cap

    return mod.VideoCapture(idx)


class Camera:
    """Thin namespace wrapper matching the canonical camera opener."""

    @staticmethod
    def open(index: int) -> Any:
        return open_camera(index, allow_fallback=True)


def _sanitize_camera_name(raw: Any) -> str | None:
    """Strip control characters, collapse whitespace, and cap camera name at 80 chars."""
    if not isinstance(raw, str):
        return None
    filtered = "".join(
        ch
        if ch in ("\t", "\n", "\r") or not (ord(ch) < 32 or 127 <= ord(ch) <= 159)
        else ""
        for ch in raw
    )
    cleaned = " ".join(filtered.split())[:80].strip()
    return cleaned or None


def _windows_directshow_names(
    enumerator: Callable[[int], Any] | None = None,
    *,
    cv2_module: Any | None = None,
) -> dict[int, str]:
    """Return ``{camera_index: hardware_name}`` for Windows DirectShow cameras.

    Lazily imports ``cv2_enumerate_cameras.enumerate_cameras`` and queries
    ``cv2.CAP_DSHOW``. Normalizes backend-encoded indices (e.g., ``700`` -> ``0``
    when ``cv2.CAP_DSHOW == 700``), sanitizes names, and returns ``{}`` on any
    import or driver error so callers gracefully fall back to generic labels.
    """
    mod = cv2_module
    if mod is None:
        try:
            import cv2 as mod  # type: ignore[no-redef]
        except Exception:
            return {}

    cap_dshow = int(getattr(mod, "CAP_DSHOW", 700))

    enum_fn = enumerator
    if enum_fn is None:
        try:
            from cv2_enumerate_cameras import enumerate_cameras  # type: ignore[import-not-found]

            enum_fn = enumerate_cameras
        except Exception:
            return {}

    try:
        devices = enum_fn(cap_dshow)
    except Exception:
        return {}

    if devices is None:
        return {}

    names: dict[int, str] = {}
    try:
        for cam in devices:
            raw_index = getattr(cam, "index", None)
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                continue
            idx = raw_index - cap_dshow if (cap_dshow > 0 and raw_index >= cap_dshow) else raw_index
            if idx < 0:
                continue
            cleaned = _sanitize_camera_name(getattr(cam, "name", None))
            if cleaned and idx not in names:
                names[idx] = cleaned
    except Exception:
        return names

    return names


def _read_linux_camera_name(
    index: int,
    *,
    platform_name: str | None = None,
    sysfs_root: Path = _LINUX_V4L2_SYSFS,
) -> str | None:
    """Read the friendly V4L2 device name on Linux, if readable."""
    plat = sys.platform if platform_name is None else platform_name
    if not plat.startswith("linux"):
        return None
    name_path = sysfs_root / f"video{index}" / "name"
    try:
        raw = name_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return _sanitize_camera_name(raw)


def _normalize_dim(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if not math.isfinite(val):
        return None
    ival = int(round(val))
    return ival if ival > 0 else None


def _normalize_resolution(
    resolution: tuple[int, int] | None,
) -> tuple[int | None, int | None]:
    if not resolution or len(resolution) != 2:
        return None, None
    w = _normalize_dim(resolution[0])
    h = _normalize_dim(resolution[1])
    if w is None or h is None:
        return None, None
    return w, h


def _probe_resolution(cap: Any) -> tuple[int | None, int | None]:
    """Read positive ``(width, height)`` from an open capture handle without leaking."""
    width: int | None = None
    height: int | None = None

    getter = getattr(cap, "get", None)
    if callable(getter):
        try:
            width = _normalize_dim(getter(_CAP_PROP_FRAME_WIDTH))
            height = _normalize_dim(getter(_CAP_PROP_FRAME_HEIGHT))
        except Exception:
            width, height = None, None

    if width is not None and height is not None:
        return width, height

    reader = getattr(cap, "read", None)
    if callable(reader):
        try:
            ret, frame = reader()
            if ret and frame is not None and hasattr(frame, "shape") and len(frame.shape) >= 2:
                fh = _normalize_dim(int(frame.shape[0]))
                fw = _normalize_dim(int(frame.shape[1]))
                if fw is not None and fh is not None:
                    return fw, fh
        except Exception:
            pass

    return None, None


def _format_camera_label(
    index: int,
    *,
    friendly_name: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> str:
    base = friendly_name if friendly_name else f"Camera {index + 1}"
    if width is not None and height is not None:
        return f"{base} ({width}×{height})"
    return base


def list_cameras(
    max_index: int = DEFAULT_MAX_PROBE_INDEX,
    *,
    active_index: int | None = None,
    active_resolution: tuple[int, int] | None = None,
    opener: Callable[[int], Any] | None = None,
    platform_name: str | None = None,
    sysfs_root: Path = _LINUX_V4L2_SYSFS,
    cv2_module: Any | None = None,
    windows_enumerator: Callable[[int], Any] | None = None,
) -> list[dict[str, Any]]:
    """Safely enumerate available cameras without ever double-opening ``active_index``.

    Args:
        max_index: Upper exclusive bound of indices to probe (default 6 -> ``0..5``).
        active_index: Camera index currently held open by the application. Included
            directly using ``active_resolution`` without opening a second handle.
        active_resolution: Optional ``(width, height)`` of the currently open camera.
        opener: Optional callable ``(index) -> capture`` (defaults to ``open_camera``
            with ``allow_fallback=False`` so Windows never falls back to slow MSMF).
        platform_name: Optional platform override for testing.
        sysfs_root: Optional Linux V4L2 sysfs path override for testing.
        cv2_module: Optional OpenCV module override for testing.
        windows_enumerator: Optional ``enumerate_cameras`` override for testing.

    Returns:
        List of ``{"index": int, "name": str, "width": int | None, "height": int | None}``.
    """
    plat = sys.platform if platform_name is None else platform_name

    if opener is None:
        def open_fn(idx: int) -> Any:
            return open_camera(
                idx,
                allow_fallback=False,
                cv2_module=cv2_module,
                platform_name=plat,
            )
    else:
        open_fn = opener

    win_names: dict[int, str] = (
        _windows_directshow_names(enumerator=windows_enumerator, cv2_module=cv2_module)
        if plat == "win32"
        else {}
    )

    def _friendly_name(idx: int) -> str | None:
        if plat == "win32":
            return win_names.get(idx)
        return _read_linux_camera_name(idx, platform_name=plat, sysfs_root=sysfs_root)

    probe_limit = max(1, min(int(max_index), MAX_CAMERA_INDEX + 1))

    cameras: list[dict[str, Any]] = []
    consecutive_misses = 0

    with _silence_opencv_logs(cv2_module):
        for index in range(probe_limit):
            if active_index is not None and index == active_index:
                w, h = _normalize_resolution(active_resolution)
                friendly = _friendly_name(index)
                cameras.append(
                    {
                        "index": index,
                        "name": _format_camera_label(
                            index, friendly_name=friendly, width=w, height=h
                        ),
                        "width": w,
                        "height": h,
                    }
                )
                consecutive_misses = 0
                continue

            cap: Any = None
            opened = False
            width: int | None = None
            height: int | None = None
            try:
                cap = open_fn(index)
                if cap is not None and cap.isOpened():
                    opened = True
                    width, height = _probe_resolution(cap)
            except Exception:
                opened = False
            finally:
                if cap is not None:
                    with contextlib.suppress(Exception):
                        cap.release()

            if opened:
                consecutive_misses = 0
                friendly = _friendly_name(index)
                cameras.append(
                    {
                        "index": index,
                        "name": _format_camera_label(
                            index, friendly_name=friendly, width=width, height=height
                        ),
                        "width": width,
                        "height": height,
                    }
                )
            else:
                consecutive_misses += 1
                # Stop early after 2 consecutive misses once index >= 2 so probing stays fast (<1s).
                if index >= 2 and consecutive_misses >= 2:
                    break

    # Ensure an active camera outside probe_limit (e.g., configured via CLI) is still listed.
    if (
        active_index is not None
        and 0 <= active_index <= MAX_CAMERA_INDEX
        and all(cam["index"] != active_index for cam in cameras)
    ):
        w, h = _normalize_resolution(active_resolution)
        friendly = _friendly_name(active_index)
        cameras.append(
            {
                "index": active_index,
                "name": _format_camera_label(
                    active_index, friendly_name=friendly, width=w, height=h
                ),
                "width": w,
                "height": h,
            }
        )

    cameras.sort(key=lambda item: int(item["index"]))
    return cameras


__all__ = [
    "DEFAULT_MAX_PROBE_INDEX",
    "MAX_CAMERA_INDEX",
    "Camera",
    "_default_capture_backend",
    "_windows_directshow_names",
    "list_cameras",
    "open_camera",
]
