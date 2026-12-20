"""Linux screen-lock adapter trying standard session/screensaver CLIs in order."""

from __future__ import annotations

import subprocess

from face_lock.lockers import LockResult

LINUX_LOCK_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("loginctl", "lock-session"),
    ("xdg-screensaver", "lock"),
    ("gnome-screensaver-command", "-l"),
)


class LinuxScreenLocker:
    """Locks Linux sessions via loginctl, xdg-screensaver, or gnome-screensaver-command."""

    def __init__(self, *, timeout: float = 5.0) -> None:
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout!r}")
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "linux"

    def lock(self) -> LockResult:
        errors: list[str] = []
        for cmd in LINUX_LOCK_COMMANDS:
            try:
                result = subprocess.run(
                    list(cmd),
                    capture_output=True,
                    timeout=self._timeout,
                    check=False,
                    shell=False,
                )
            except FileNotFoundError:
                errors.append(f"{cmd[0]}: not found")
                continue
            except subprocess.TimeoutExpired:
                errors.append(f"{cmd[0]}: timed out after {self._timeout}s")
                continue
            except OSError as exc:
                errors.append(f"{cmd[0]}: {exc}")
                continue

            if result.returncode == 0:
                return LockResult(success=True, locker=self.name, method=cmd[0])

            stderr_text = (result.stderr or b"").decode("utf-8", errors="replace").strip()
            detail = f" ({stderr_text})" if stderr_text else ""
            errors.append(f"{cmd[0]}: exited {result.returncode}{detail}")

        return LockResult(
            success=False,
            locker=self.name,
            error="; ".join(errors) if errors else "All Linux lock methods failed.",
        )
