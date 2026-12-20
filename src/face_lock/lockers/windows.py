"""Windows native screen-lock adapter using ``user32.LockWorkStation``."""

from __future__ import annotations

import ctypes
from typing import Any

from face_lock.lockers import LockResult


class WindowsScreenLocker:
    """Locks Windows sessions natively via ``ctypes.windll.user32.LockWorkStation()``."""

    def __init__(self, *, windll: Any = None) -> None:
        self._windll = windll

    @property
    def name(self) -> str:
        return "windows"

    def lock(self) -> LockResult:
        windll = self._windll if self._windll is not None else getattr(ctypes, "windll", None)
        if windll is None:
            return LockResult(
                success=False,
                locker=self.name,
                method="user32.LockWorkStation",
                error="ctypes.windll is not available on this platform.",
            )

        try:
            result = windll.user32.LockWorkStation()
        except Exception as exc:
            return LockResult(
                success=False,
                locker=self.name,
                method="user32.LockWorkStation",
                error=f"LockWorkStation raised {type(exc).__name__}: {exc}",
            )

        if bool(result):
            return LockResult(
                success=True,
                locker=self.name,
                method="user32.LockWorkStation",
            )

        last_err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
        return LockResult(
            success=False,
            locker=self.name,
            method="user32.LockWorkStation",
            error=f"LockWorkStation returned 0 (last_error={last_err}).",
        )
