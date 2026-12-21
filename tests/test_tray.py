"""Unit tests for programmatic Pillow tray icons and mocked pystray menu callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_lock.lockers import LockResult
from face_lock.state_machine import GuardMode
from face_lock.storage import save_encodings
from face_lock.tray import FaceLockTray, render_tray_icon
from face_lock.web.controller import FaceLockController


class _FakeMenuItem:
    def __init__(self, text: Any, action: Any = None, **kwargs: Any) -> None:
        self.text = text
        self.action = action
        self.kwargs = kwargs


class _FakeMenu:
    SEPARATOR = "---"

    def __init__(self, *items: Any) -> None:
        self.items = items


class _FakeIcon:
    def __init__(self, name: str, icon: Any, title: str, menu: Any = None) -> None:
        self.name = name
        self.icon = icon
        self.title = title
        self.menu = menu
        self.stopped = False
        self.updated_menu = 0
        self.ran = False

    def update_menu(self) -> None:
        self.updated_menu += 1

    def run(self) -> None:
        self.ran = True

    def stop(self) -> None:
        self.stopped = True


class _FakePystray:
    Menu = _FakeMenu
    MenuItem = _FakeMenuItem
    Icon = _FakeIcon


class _FakeLocker:
    @property
    def name(self) -> str:
        return "mock"

    def lock(self) -> LockResult:
        return LockResult(success=True, locker="mock", method="noop")

    def is_screen_locked(self) -> bool | None:
        return False


class _FakeCamera:
    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        return True, np.zeros((32, 32, 3), dtype=np.uint8)

    def release(self) -> None:
        return None


class _FakeRecognizer:
    def ensure_ready(self) -> None:
        return None


def test_render_tray_icon_produces_distinct_64x64_rgba_images() -> None:
    armed = render_tray_icon("armed")
    disarmed = render_tray_icon("disarmed")
    error = render_tray_icon("camera_error")
    alert = render_tray_icon("alert")

    for img in (armed, disarmed, error, alert):
        assert img.size == (64, 64)
        assert img.mode == "RGBA"

    assert armed.tobytes() != disarmed.tobytes()
    assert armed.tobytes() != error.tobytes()
    assert error.tobytes() != alert.tobytes()

    with pytest.raises(ValueError, match="size"):
        render_tray_icon("armed", size=8)


def test_tray_menu_callbacks_control_controller_and_quit(tmp_path: Path) -> None:
    enc_path = tmp_path / "encodings.npz"
    save_encodings(np.zeros((1, 128), dtype=np.float64), path=enc_path)

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=enc_path,
        snapshots_dir=tmp_path / "snapshots",
        recognizer=_FakeRecognizer(),  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=lambda _idx: _FakeCamera(),
        annotate_preview=False,
    )

    opened_urls: list[str] = []
    quit_called = False

    def on_quit() -> None:
        nonlocal quit_called
        quit_called = True

    tray = FaceLockTray(
        controller,
        "http://127.0.0.1:8765",
        on_quit=on_quit,
        open_url=opened_urls.append,
        pystray_module=_FakePystray,
    )
    try:
        icon = tray.build_icon()
        assert icon.name == "face-lock"
        assert icon.icon.size == (64, 64)

        assert tray.status_label() == "FaceLock — Disarmed"
        assert tray.toggle_arm_label() == "Arm Guard"

        # Open Dashboard callback
        tray.handle_open_dashboard()
        assert opened_urls == ["http://127.0.0.1:8765"]

        # Arm / Disarm toggle
        tray.handle_toggle_arm()
        assert controller.get_status()["armed"] is True
        assert tray.toggle_arm_label() == "Disarm"

        tray.handle_toggle_arm()
        assert controller.get_status()["armed"] is False
        assert tray.toggle_arm_label() == "Arm Guard"

        # Mode selection radio submenu
        assert tray.is_mode_selected(GuardMode.INTRUDER_GUARD) is True
        tray.handle_select_mode(GuardMode.SHOULDER_SURF)
        assert tray.is_mode_selected(GuardMode.SHOULDER_SURF) is True
        assert controller.get_status()["mode"] == "shoulder_surf"

        # Quit stops tray icon and invokes on_quit
        tray.handle_quit()
        assert icon.stopped is True
        assert quit_called is True
    finally:
        controller.shutdown()
