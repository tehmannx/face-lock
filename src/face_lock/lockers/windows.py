"""Windows native screen-lock adapter using ``user32`` via ``ctypes.WinDLL``."""

from __future__ import annotations

import ctypes
from typing import Any

from face_lock.lockers import LockResult

DESKTOP_SWITCHDESKTOP = 0x0100


class WindowsScreenLocker:
    """Locks Windows sessions natively via ``user32.LockWorkStation()`` and detects
    lock state via ``OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)``.
    """

    def __init__(self, *, user32: Any = None, windll: Any = None) -> None:
        self._user32 = user32
        self._windll = windll
        self._cached_user32: Any = None

    @property
    def name(self) -> str:
        return "windows"

    def _get_user32(self) -> Any:
        if self._user32 is not None:
            return self._user32
        if self._windll is not None:
            return self._windll.user32
        if self._cached_user32 is not None:
            return self._cached_user32

        win_dll_cls = getattr(ctypes, "WinDLL", None)
        if win_dll_cls is None:
            return None

        user32 = win_dll_cls("user32", use_last_error=True)
        user32.LockWorkStation.argtypes = []
        user32.LockWorkStation.restype = ctypes.c_bool
        user32.OpenInputDesktop.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        user32.OpenInputDesktop.restype = ctypes.c_void_p
        user32.CloseDesktop.argtypes = [ctypes.c_void_p]
        user32.CloseDesktop.restype = ctypes.c_bool
        self._cached_user32 = user32
        return user32

    def lock(self) -> LockResult:
        try:
            user32 = self._get_user32()
        except Exception as exc:
            return LockResult(
                success=False,
                locker=self.name,
                method="user32.LockWorkStation",
                error=f"Failed to load user32.dll: {exc}",
            )

        if user32 is None:
            return LockResult(
                success=False,
                locker=self.name,
                method="user32.LockWorkStation",
                error="ctypes.WinDLL is not available on this platform.",
            )

        try:
            result = user32.LockWorkStation()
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

    def is_screen_locked(self) -> bool | None:
        """Detect Windows workstation lock state via ``OpenInputDesktop``.

        Returns ``True`` when ``OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)``
        returns NULL/0 (input desktop is locked/Winlogon), ``False`` when a handle
        is returned (closing the handle in ``finally``), or ``None`` if unavailable.
        """
        try:
            user32 = self._get_user32()
        except Exception:
            return None

        if user32 is None:
            return None

        try:
            handle = user32.OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)
        except Exception:
            return None

        if not handle:
            return True

        try:
            return False
        finally:
            user32.CloseDesktop(handle)
