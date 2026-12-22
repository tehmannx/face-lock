"""macOS screen-lock adapter preserving the original 3-method fallback sequence."""

from __future__ import annotations

import subprocess
import sys

from face_lock.lockers import LockResult
from face_lock.runtime import is_frozen

# Preserved verbatim from original faceguard.py (do not reorder):
# 1. CGSession -suspend: most direct lock, no UI side-effects
# 2. AppleScript Cmd+Ctrl+Q shortcut (requires Accessibility permission)
# 3. pmset sleepnow: sleeps the display/system; locks if "require password" is on
MACOS_LOCK_COMMANDS: tuple[tuple[str, ...], ...] = (
    (
        "/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession",
        "-suspend",
    ),
    (
        "osascript",
        "-e",
        'tell application "System Events" to keystroke "q" using {command down, control down}',
    ),
    (
        "pmset",
        "sleepnow",
    ),
)

# Probe script run in a subprocess on macOS — keeps OpenCV camera access off the
# main/monitor thread during lock wait to avoid AVFoundation cross-thread issues.
_MACOS_CAMERA_PROBE = (
    "import cv2, sys; "
    "c = cv2.VideoCapture(int(sys.argv[1])); "
    "ret, _ = c.read(); "
    "c.release(); "
    "sys.exit(0 if ret else 1)"
)


def build_macos_camera_probe_command(camera_index: int) -> list[str]:
    """Build the isolated subprocess command for macOS camera unlock probing.

    When running inside a PyInstaller frozen binary, ``sys.executable`` is the
    bundled FaceLock executable rather than a Python interpreter, so ``-c`` would
    fail. Route frozen probes through the lightweight ``--internal-camera-probe``
    CLI flag instead while preserving source-mode ``-c`` behavior.
    """
    idx_arg = str(int(camera_index))
    if is_frozen():
        return [sys.executable, "--internal-camera-probe", idx_arg]
    return [sys.executable, "-c", _MACOS_CAMERA_PROBE, idx_arg]


class MacOSScreenLocker:
    """Locks macOS sessions using the proven 3-method fallback sequence."""

    def __init__(self, *, timeout: float = 5.0, camera_index: int = 0) -> None:
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout!r}")
        self._timeout = timeout
        self._camera_index = camera_index

    @property
    def name(self) -> str:
        return "macos"

    def lock(self) -> LockResult:
        errors: list[str] = []
        for cmd in MACOS_LOCK_COMMANDS:
            method_name = cmd[0].rsplit("/", 1)[-1]
            try:
                result = subprocess.run(
                    list(cmd),
                    capture_output=True,
                    timeout=self._timeout,
                    check=False,
                    shell=False,
                )
            except FileNotFoundError:
                errors.append(f"{method_name}: not found")
                continue
            except subprocess.TimeoutExpired:
                errors.append(f"{method_name}: timed out after {self._timeout}s")
                continue
            except OSError as exc:
                errors.append(f"{method_name}: {exc}")
                continue

            if result.returncode == 0:
                return LockResult(success=True, locker=self.name, method=method_name)

            stderr_text = (result.stderr or b"").decode("utf-8", errors="replace").strip()
            detail = f" ({stderr_text})" if stderr_text else ""
            errors.append(f"{method_name}: exited {result.returncode}{detail}")

        return LockResult(
            success=False,
            locker=self.name,
            error="; ".join(errors) if errors else "All macOS lock methods failed.",
        )

    def is_screen_locked(self, *, camera_index: int | None = None) -> bool | None:
        """Probe macOS unlock state via isolated subprocess OpenCV camera check.

        Returns ``False`` once the camera becomes readable again (screen unlocked),
        and ``True`` while the camera remains blocked by the lock screen.
        """
        idx = self._camera_index if camera_index is None else camera_index
        probe_timeout = min(self._timeout, 4.0)
        try:
            proc = subprocess.run(
                build_macos_camera_probe_command(idx),
                capture_output=True,
                timeout=probe_timeout,
                check=False,
                shell=False,
            )
            return proc.returncode != 0
        except Exception:
            return True
