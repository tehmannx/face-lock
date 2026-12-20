"""macOS screen-lock adapter preserving the original 3-method fallback sequence."""

from __future__ import annotations

import subprocess

from face_lock.lockers import LockResult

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


class MacOSScreenLocker:
    """Locks macOS sessions using the proven 3-method fallback sequence."""

    def __init__(self, *, timeout: float = 5.0) -> None:
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout!r}")
        self._timeout = timeout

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
