"""Cross-platform screen-locking adapters and platform factory."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class UnsupportedPlatformError(NotImplementedError):
    """Raised when no screen-lock adapter is available for the requested platform."""


@dataclass(frozen=True)
class LockResult:
    """Outcome of a screen-lock attempt."""

    success: bool
    locker: str
    method: str = ""
    error: str = ""


@runtime_checkable
class ScreenLocker(Protocol):
    """Protocol implemented by OS-specific screen-lock adapters."""

    @property
    def name(self) -> str:
        ...

    def lock(self) -> LockResult:
        ...

    def is_screen_locked(self) -> bool | None:
        """Return True if locked, False if unlocked, or None if state is unknown."""
        ...


def get_screen_locker(platform_name: str | None = None) -> ScreenLocker:
    """Return the screen-lock adapter for ``platform_name`` (defaults to ``sys.platform``)."""
    from face_lock.lockers.linux import LinuxScreenLocker
    from face_lock.lockers.macos import MacOSScreenLocker
    from face_lock.lockers.windows import WindowsScreenLocker

    raw = (sys.platform if platform_name is None else platform_name).strip().lower()
    if raw in {"win32", "cygwin", "msys", "windows"}:
        return WindowsScreenLocker()
    if raw in {"darwin", "macos"}:
        return MacOSScreenLocker()
    if raw.startswith("linux"):
        return LinuxScreenLocker()
    raise UnsupportedPlatformError(f"Unsupported platform for screen locking: {raw!r}")


__all__ = [
    "LockResult",
    "ScreenLocker",
    "UnsupportedPlatformError",
    "get_screen_locker",
]
