"""Linux screen-lock adapter trying standard session/screensaver CLIs in order."""

from __future__ import annotations

import os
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

    def _run_probe(self, cmd: list[str]) -> str | None:
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self._timeout,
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
        session_id = os.environ.get("XDG_SESSION_ID", "").strip() or "auto"
        hint = self._run_probe(
            ["loginctl", "show-session", session_id, "-p", "LockedHint", "--value"]
        )
        if hint == "yes":
            return True
        if hint == "no":
            saw_unlocked = True

        gnome_status = self._run_probe(["gnome-screensaver-command", "-q"])
        if gnome_status is not None:
            if "is active" in gnome_status:
                return True
            if "is inactive" in gnome_status:
                saw_unlocked = True

        dbus_probes = (
            (
                "org.freedesktop.ScreenSaver",
                "/org/freedesktop/ScreenSaver",
                "org.freedesktop.ScreenSaver.GetActive",
            ),
            (
                "org.gnome.ScreenSaver",
                "/org/gnome/ScreenSaver",
                "org.gnome.ScreenSaver.GetActive",
            ),
        )
        for dest, obj_path, method in dbus_probes:
            reply = self._run_probe(
                [
                    "dbus-send",
                    "--session",
                    "--print-reply=literal",
                    f"--dest={dest}",
                    obj_path,
                    method,
                ]
            )
            if reply is not None:
                if "boolean true" in reply:
                    return True
                if "boolean false" in reply:
                    saw_unlocked = True

        return False if saw_unlocked else None
