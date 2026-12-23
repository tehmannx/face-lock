"""Linux screen-lock adapter trying standard session/screensaver CLIs in order."""

from __future__ import annotations

import os
import subprocess
import time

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

    def _run_probe(self, cmd: list[str], *, timeout: float | None = None) -> str | None:
        probe_timeout = self._timeout if timeout is None else timeout
        if probe_timeout <= 0:
            return None
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=probe_timeout,
                check=False,
                shell=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None
        if result.returncode != 0:
            return None
        return (result.stdout or b"").decode("utf-8", errors="replace").strip().lower()

    def is_screen_locked(self) -> bool | None:
        """Query Linux desktop lock state via loginctl, gnome-screensaver, or D-Bus."""
        saw_unlocked = False
        deadline = time.monotonic() + min(self._timeout, 3.5)
        session_id = os.environ.get("XDG_SESSION_ID", "").strip() or "auto"

        probes: tuple[tuple[list[str], str, str, bool], ...] = (
            (
                ["loginctl", "show-session", session_id, "-p", "LockedHint", "--value"],
                "yes",
                "no",
                True,
            ),
            (
                ["gnome-screensaver-command", "-q"],
                "is active",
                "is inactive",
                False,
            ),
            (
                [
                    "dbus-send",
                    "--session",
                    "--print-reply=literal",
                    "--dest=org.freedesktop.ScreenSaver",
                    "/org/freedesktop/ScreenSaver",
                    "org.freedesktop.ScreenSaver.GetActive",
                ],
                "boolean true",
                "boolean false",
                False,
            ),
            (
                [
                    "dbus-send",
                    "--session",
                    "--print-reply=literal",
                    "--dest=org.gnome.ScreenSaver",
                    "/org/gnome/ScreenSaver",
                    "org.gnome.ScreenSaver.GetActive",
                ],
                "boolean true",
                "boolean false",
                False,
            ),
        )

        for cmd, locked_marker, unlocked_marker, exact in probes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            reply = self._run_probe(cmd, timeout=min(remaining, 1.5))
            if reply is None:
                continue
            if exact:
                if reply == locked_marker:
                    return True
                if reply == unlocked_marker:
                    saw_unlocked = True
            else:
                if locked_marker in reply:
                    return True
                if unlocked_marker in reply:
                    saw_unlocked = True

        return False if saw_unlocked else None
