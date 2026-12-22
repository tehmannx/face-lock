"""Safe cross-platform camera opening and multi-camera enumeration helpers."""

from __future__ import annotations

import contextlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

MAX_CAMERA_INDEX: int = 15
DEFAULT_MAX_PROBE_INDEX: int = 6

_CAP_PROP_FRAME_WIDTH: int = 3
_CAP_PROP_FRAME_HEIGHT: int = 4
_LINUX_V4L2_SYSFS: Path = Path("/sys/class/video4linux")


def open_camera(index: int) -> Any:
    """Open camera ``index`` with the canonical OpenCV capture backend for this OS.

    Using a single shared opener across ``Camera.open()``, monitoring, enrollment,
    and ``list_cameras()`` guarantees enumerated indices map 1:1 to runtime indices.
    """
    import cv2

    return cv2.VideoCapture(int(index))


class Camera:
    """Thin namespace wrapper matching the canonical camera opener."""

    @staticmethod
    def open(index: int) -> Any:
        return open_camera(index)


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
        raw = name_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not raw:
        return None
    # Collapse internal whitespace/newlines and bound length for clean UI labels.
    cleaned = " ".join(raw.split())[:80]
    return cleaned or None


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
) -> list[dict[str, Any]]:
    """Safely enumerate available cameras without ever double-opening ``active_index``.

    Args:
        max_index: Upper exclusive bound of indices to probe (default 6 -> ``0..5``).
        active_index: Camera index currently held open by the application. Included
            directly using ``active_resolution`` without opening a second handle.
        active_resolution: Optional ``(width, height)`` of the currently open camera.
        opener: Optional callable ``(index) -> capture`` (defaults to ``Camera.open``).
        platform_name: Optional platform override for testing.
        sysfs_root: Optional Linux V4L2 sysfs path override for testing.

    Returns:
        List of ``{"index": int, "name": str, "width": int | None, "height": int | None}``.
    """
    open_fn = Camera.open if opener is None else opener
    probe_limit = max(1, min(int(max_index), MAX_CAMERA_INDEX + 1))

    cameras: list[dict[str, Any]] = []
    consecutive_misses = 0

    for index in range(probe_limit):
        if active_index is not None and index == active_index:
            w, h = _normalize_resolution(active_resolution)
            friendly = _read_linux_camera_name(
                index, platform_name=platform_name, sysfs_root=sysfs_root
            )
            cameras.append(
                {
                    "index": index,
                    "name": _format_camera_label(index, friendly_name=friendly, width=w, height=h),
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
            friendly = _read_linux_camera_name(
                index, platform_name=platform_name, sysfs_root=sysfs_root
            )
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
        friendly = _read_linux_camera_name(
            active_index, platform_name=platform_name, sysfs_root=sysfs_root
        )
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
    "list_cameras",
    "open_camera",
]
