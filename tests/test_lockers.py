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
from face_lock.lockers.windows import WindowsScreenLocker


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
        result = WindowsScreenLocker().lock()
        assert result.success is False
        assert "not available" in result.error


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
