"""Unit tests for cross-platform Windows, Linux, and macOS screen-lock adapters."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from face_lock.lockers import (
    ScreenLocker,
    UnsupportedPlatformError,
    get_screen_locker,
)
from face_lock.lockers.linux import LINUX_LOCK_COMMANDS, LinuxScreenLocker
from face_lock.lockers.macos import MACOS_LOCK_COMMANDS, MacOSScreenLocker
from face_lock.lockers.windows import DESKTOP_SWITCHDESKTOP, WindowsScreenLocker


class TestLockerFactory:
    @pytest.mark.parametrize(
        ("platform_name", "expected_name"),
        [
            ("win32", "windows"),
            ("windows", "windows"),
            ("darwin", "macos"),
            ("macos", "macos"),
            ("linux", "linux"),
            ("linux2", "linux"),
        ],
    )
    def test_factory_returns_expected_adapter(self, platform_name: str, expected_name: str) -> None:
        locker = get_screen_locker(platform_name)
        assert isinstance(locker, ScreenLocker)
        assert locker.name == expected_name

    def test_factory_rejects_unknown_platform(self) -> None:
        with pytest.raises(UnsupportedPlatformError):
            get_screen_locker("freebsd14")


class TestWindowsScreenLocker:
    def test_locks_when_lock_workstation_returns_nonzero(self) -> None:
        mock_user32 = MagicMock()
        mock_user32.LockWorkStation.return_value = 1
        windll = SimpleNamespace(user32=mock_user32)

        result = WindowsScreenLocker(windll=windll).lock()
        assert result.success is True
        assert result.locker == "windows"
        assert result.method == "user32.LockWorkStation"
        mock_user32.LockWorkStation.assert_called_once_with()

    def test_reports_failure_when_lock_workstation_returns_zero(self) -> None:
        mock_user32 = MagicMock()
        mock_user32.LockWorkStation.return_value = 0
        windll = SimpleNamespace(user32=mock_user32)

        result = WindowsScreenLocker(windll=windll).lock()
        assert result.success is False
        assert result.locker == "windows"
        assert "returned 0" in result.error

    def test_handles_missing_windll_on_non_windows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("face_lock.lockers.windows.ctypes", SimpleNamespace())
        locker = WindowsScreenLocker()
        result = locker.lock()
        assert result.success is False
        assert "not available" in result.error
        assert locker.is_screen_locked() is None

    def test_loads_user32_with_use_last_error_and_detects_lock_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        win_dll_calls: list[tuple[tuple, dict]] = []
        mock_user32 = MagicMock()
        mock_user32.LockWorkStation.return_value = 0
        mock_user32.OpenInputDesktop.side_effect = [0, 0x1234]

        def fake_win_dll(*args, **kwargs):
            win_dll_calls.append((args, kwargs))
            return mock_user32

        fake_ctypes = SimpleNamespace(
            WinDLL=fake_win_dll,
            c_int=object(),
            c_uint32=object(),
            c_void_p=object(),
            get_last_error=lambda: 5,
        )
        monkeypatch.setattr("face_lock.lockers.windows.ctypes", fake_ctypes)

        locker = WindowsScreenLocker()
        lock_res = locker.lock()
        assert lock_res.success is False
        assert "last_error=5" in lock_res.error
        assert win_dll_calls == [(("user32",), {"use_last_error": True})]

        # Verify Win32 BOOL maps to 32-bit c_int and HDESK maps to c_void_p.
        assert mock_user32.LockWorkStation.restype is fake_ctypes.c_int
        assert mock_user32.OpenInputDesktop.argtypes == [
            fake_ctypes.c_uint32,
            fake_ctypes.c_int,
            fake_ctypes.c_uint32,
        ]
        assert mock_user32.OpenInputDesktop.restype is fake_ctypes.c_void_p
        assert mock_user32.CloseDesktop.argtypes == [fake_ctypes.c_void_p]
        assert mock_user32.CloseDesktop.restype is fake_ctypes.c_int

        # OpenInputDesktop returns 0 -> locked (True), CloseDesktop NOT called.
        assert locker.is_screen_locked() is True
        mock_user32.OpenInputDesktop.assert_called_with(0, False, DESKTOP_SWITCHDESKTOP)
        mock_user32.CloseDesktop.assert_not_called()

        # OpenInputDesktop returns non-zero handle -> unlocked (False) & CloseDesktop called.
        assert locker.is_screen_locked() is False
        mock_user32.CloseDesktop.assert_called_once_with(0x1234)


class TestLinuxScreenLocker:
    def test_tries_loginctl_first_without_shell(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[list[str], dict]] = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_run)
        result = LinuxScreenLocker(timeout=4.0).lock()

        assert result.success is True
        assert result.locker == "linux"
        assert result.method == "loginctl"
        assert len(calls) == 1
        assert calls[0][0] == ["loginctl", "lock-session"]
        assert calls[0][1]["shell"] is False
        assert calls[0][1]["timeout"] == 4.0

    def test_falls_back_through_all_three_linux_methods(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called_cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            assert kwargs["shell"] is False
            assert kwargs["timeout"] == 5.0
            called_cmds.append(cmd)
            if cmd[0] == "loginctl":
                raise FileNotFoundError("loginctl")
            if cmd[0] == "xdg-screensaver":
                return subprocess.CompletedProcess(cmd, 1, b"", b"no screensaver")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_run)
        result = LinuxScreenLocker().lock()

        assert result.success is True
        assert result.method == "gnome-screensaver-command"
        assert called_cmds == [list(c) for c in LINUX_LOCK_COMMANDS]

    def test_all_fail_returns_aggregated_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, timeout=5.0)

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_run)
        result = LinuxScreenLocker().lock()
        assert result.success is False
        assert "loginctl" in result.error
        assert "xdg-screensaver" in result.error
        assert "gnome-screensaver-command" in result.error

    def test_is_screen_locked_loginctl_yes_no_and_session_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called_cmds: list[list[str]] = []
        outputs = iter([b"yes\n", b"no\n"])

        def fake_run(cmd, **kwargs):
            assert kwargs["shell"] is False
            called_cmds.append(cmd)
            if cmd[0] == "loginctl":
                return subprocess.CompletedProcess(cmd, 0, next(outputs), b"")
            raise FileNotFoundError(cmd[0])

        monkeypatch.setenv("XDG_SESSION_ID", "42")
        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_run)

        locker = LinuxScreenLocker()
        assert locker.is_screen_locked() is True
        assert locker.is_screen_locked() is False
        assert called_cmds[0] == [
            "loginctl",
            "show-session",
            "42",
            "-p",
            "LockedHint",
            "--value",
        ]
        assert called_cmds[1] == [
            "loginctl",
            "show-session",
            "42",
            "-p",
            "LockedHint",
            "--value",
        ]

    def test_is_screen_locked_falls_back_to_gnome_and_dbus_never_xdg(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("XDG_SESSION_ID", raising=False)

        # Fallback to gnome-screensaver-command -q (never calling xdg-screensaver status).
        def fake_gnome(cmd, **kwargs):
            assert kwargs["shell"] is False
            assert 0 < kwargs["timeout"] <= 1.5
            assert cmd[0] != "xdg-screensaver"
            if cmd[0] == "loginctl":
                assert cmd[2] == "auto"
                raise FileNotFoundError("loginctl")
            if cmd == ["gnome-screensaver-command", "-q"]:
                return subprocess.CompletedProcess(cmd, 0, b"The screensaver is inactive\n", b"")
            if cmd[0] == "dbus-send":
                raise FileNotFoundError("dbus-send")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_gnome)
        assert LinuxScreenLocker().is_screen_locked() is False

        # Fallback to D-Bus org.freedesktop.ScreenSaver.GetActive.
        def fake_dbus_freedesktop(cmd, **kwargs):
            assert kwargs["shell"] is False
            assert cmd[0] != "xdg-screensaver"
            if cmd[0] in {"loginctl", "gnome-screensaver-command"}:
                raise FileNotFoundError(cmd[0])
            if cmd[0] == "dbus-send" and "--dest=org.freedesktop.ScreenSaver" in cmd:
                return subprocess.CompletedProcess(cmd, 0, b"   boolean true\n", b"")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_dbus_freedesktop)
        assert LinuxScreenLocker().is_screen_locked() is True

        # Fallback to D-Bus org.gnome.ScreenSaver.GetActive when freedesktop fails.
        def fake_dbus_gnome(cmd, **kwargs):
            assert kwargs["shell"] is False
            assert cmd[0] != "xdg-screensaver"
            if cmd[0] in {"loginctl", "gnome-screensaver-command"}:
                return subprocess.CompletedProcess(cmd, 1, b"", b"unsupported")
            if cmd[0] == "dbus-send" and "--dest=org.freedesktop.ScreenSaver" in cmd:
                return subprocess.CompletedProcess(cmd, 1, b"", b"service unknown")
            if cmd[0] == "dbus-send" and "--dest=org.gnome.ScreenSaver" in cmd:
                return subprocess.CompletedProcess(cmd, 0, b"   boolean false\n", b"")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_dbus_gnome)
        assert LinuxScreenLocker().is_screen_locked() is False

        # All authoritative probes fail -> returns None (and never invokes xdg-screensaver).
        seen_bins: list[str] = []

        def fake_all_fail(cmd, **kwargs):
            seen_bins.append(cmd[0])
            raise FileNotFoundError(cmd[0])

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_all_fail)
        assert LinuxScreenLocker().is_screen_locked() is None
        assert "xdg-screensaver" not in seen_bins

    def test_linux_loginctl_no_still_checks_fallback_screensavers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Carryover #1: loginctl LockedHint=no must not short-circuit fallback probes."""
        probed: list[str] = []

        def fake_run(cmd, **kwargs):
            probed.append(cmd[0])
            if cmd[0] == "loginctl":
                return subprocess.CompletedProcess(cmd, 0, b"no\n", b"")
            if cmd[0] == "gnome-screensaver-command":
                return subprocess.CompletedProcess(cmd, 0, b"The screensaver is active\n", b"")
            return subprocess.CompletedProcess(cmd, 1, b"", b"")

        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_run)
        assert LinuxScreenLocker().is_screen_locked() is True
        assert probed == ["loginctl", "gnome-screensaver-command"]

    def test_is_screen_locked_bounds_cumulative_timeout_and_breaks_at_deadline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """QA-002: Combined unlock probes obey min(timeout, 3.5)s deadline and <=1.5s per probe."""
        now = [100.0]
        seen: list[tuple[str, float]] = []

        def fake_monotonic() -> float:
            return now[0]

        def fake_run(cmd, **kwargs):
            t = float(kwargs["timeout"])
            seen.append((cmd[0], round(t, 4)))
            # Simulate each probe consuming its entire allotted timeout.
            now[0] += t
            raise subprocess.TimeoutExpired(cmd, timeout=t)

        monkeypatch.setattr("face_lock.lockers.linux.time.monotonic", fake_monotonic)
        monkeypatch.setattr("face_lock.lockers.linux.subprocess.run", fake_run)

        # Default timeout=5.0 -> shared deadline capped at 3.5s -> 1.5 + 1.5 + 0.5, 4th skipped.
        assert LinuxScreenLocker(timeout=5.0).is_screen_locked() is None
        assert seen == [
            ("loginctl", 1.5),
            ("gnome-screensaver-command", 1.5),
            ("dbus-send", 0.5),
        ]
        assert round(sum(t for _, t in seen), 4) == 3.5

        # Smaller explicit timeout=2.0 -> shared deadline 2.0s -> 1.5 + 0.5, rest skipped.
        seen.clear()
        now[0] = 200.0
        assert LinuxScreenLocker(timeout=2.0).is_screen_locked() is None
        assert seen == [
            ("loginctl", 1.5),
            ("gnome-screensaver-command", 0.5),
        ]


class TestMacOSScreenLocker:
    def test_preserves_exact_three_method_fallback_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expected_cmds = [
            [
                "/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession",
                "-suspend",
            ],
            [
                "osascript",
                "-e",
                (
                    'tell application "System Events" to keystroke "q" '
                    "using {command down, control down}"
                ),
            ],
            ["pmset", "sleepnow"],
        ]
        assert [list(c) for c in MACOS_LOCK_COMMANDS] == expected_cmds

        called_cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            assert kwargs["shell"] is False
            assert kwargs["timeout"] == 5.0
            called_cmds.append(cmd)
            if cmd[0] == "pmset":
                return subprocess.CompletedProcess(cmd, 0, b"", b"")
            return subprocess.CompletedProcess(cmd, 1, b"", b"failed")

        monkeypatch.setattr("face_lock.lockers.macos.subprocess.run", fake_run)
        result = MacOSScreenLocker().lock()

        assert result.success is True
        assert result.locker == "macos"
        assert result.method == "pmset"
        assert called_cmds == expected_cmds

    def test_stops_at_first_successful_macos_method(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called_cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            called_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        monkeypatch.setattr("face_lock.lockers.macos.subprocess.run", fake_run)
        result = MacOSScreenLocker().lock()

        assert result.success is True
        assert result.method == "CGSession"
        assert len(called_cmds) == 1

    def test_macos_is_screen_locked_uses_subprocess_camera_probe(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        return_codes = iter([1, 0])

        def fake_run(cmd, **kwargs):
            assert kwargs["shell"] is False
            assert kwargs["timeout"] <= 4.0
            assert cmd[1] == "-c"
            assert cmd[3] == "2"
            return subprocess.CompletedProcess(cmd, next(return_codes), b"", b"")

        monkeypatch.setattr("face_lock.lockers.macos.subprocess.run", fake_run)
        locker = MacOSScreenLocker(timeout=10.0)
        assert locker.is_screen_locked(camera_index=2) is True
        assert locker.is_screen_locked(camera_index=2) is False

    def test_macos_is_screen_locked_uses_internal_probe_flag_when_frozen(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from face_lock.lockers.macos import build_macos_camera_probe_command

        monkeypatch.setattr("sys.frozen", True, raising=False)
        cmd = build_macos_camera_probe_command(3)
        assert cmd[1:] == ["--internal-camera-probe", "3"]
        assert "-c" not in cmd

        seen_cmds: list[list[str]] = []

        def fake_run(proc_cmd, **kwargs):
            assert kwargs["shell"] is False
            assert kwargs["timeout"] <= 4.0
            seen_cmds.append(proc_cmd)
            return subprocess.CompletedProcess(proc_cmd, 0, b"", b"")

        monkeypatch.setattr("face_lock.lockers.macos.subprocess.run", fake_run)
        locker = MacOSScreenLocker(timeout=5.0)
        assert locker.is_screen_locked(camera_index=3) is False
        assert seen_cmds == [cmd]
