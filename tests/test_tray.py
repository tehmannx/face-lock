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
    controller.update_config({"language": "en"})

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

        assert tray.status_label() == "FaceLock — PAUSED"
        assert tray.toggle_arm_label() == "Start Protection"

        # Open Dashboard callback
        tray.handle_open_dashboard()
        assert opened_urls == ["http://127.0.0.1:8765"]

        # Start / Stop Protection toggle
        tray.handle_toggle_arm()
        assert controller.get_status()["armed"] is True
        assert tray.status_label() == "FaceLock — ACTIVE"
        assert tray.toggle_arm_label() == "Stop Protection"

        tray.handle_toggle_arm()
        assert controller.get_status()["armed"] is False
        assert tray.toggle_arm_label() == "Start Protection"

        # Switching language dynamically updates all tray labels immediately!
        controller.update_config({"language": "de"})
        assert tray.status_label() == "FaceLock — PAUSIERT"
        assert tray.toggle_arm_label() == "Schutz starten"
        assert tray.open_dashboard_label() == "Dashboard öffnen"
        assert tray.mode_menu_label() == "Schutzmodus"
        assert tray.mode_label(GuardMode.INTRUDER_GUARD) == "Eindringlingsschutz"
        assert tray.quit_label() == "Beenden"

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


def test_tray_menu_item_callable_signatures_match_pystray_contract(tmp_path: Path) -> None:
    """Every MenuItem callback must strictly match pystray's signature validator."""
    import inspect

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=_FakeRecognizer(),  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=lambda _idx: _FakeCamera(),
        annotate_preview=False,
    )
    try:
        tray = FaceLockTray(controller, "http://127.0.0.1:8765", pystray_module=_FakePystray)
        menu = tray.build_menu()

        def _check_menu(fake_menu: _FakeMenu) -> None:
            for item in fake_menu.items:
                if item == _FakeMenu.SEPARATOR:
                    continue
                if callable(item.text):
                    assert len(inspect.signature(item.text).parameters) == 1
                if isinstance(item.action, _FakeMenu):
                    _check_menu(item.action)
                elif callable(item.action):
                    assert len(inspect.signature(item.action).parameters) in (0, 1, 2)
                for kw in ("checked", "enabled", "visible"):
                    cb = item.kwargs.get(kw)
                    if callable(cb):
                        assert len(inspect.signature(cb).parameters) == 1

        _check_menu(menu)
    finally:
        controller.shutdown()


def test_tray_build_menu_validates_with_real_pystray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate FaceLockTray.build_menu() against real pystray.MenuItem signature checks.

    Sets ``PYSTRAY_BACKEND=dummy`` so pystray's real ``Menu`` / ``MenuItem`` validation
    runs cleanly on headless Linux CI (no ``$DISPLAY``) as well as Windows and macOS.
    """
    monkeypatch.setenv("PYSTRAY_BACKEND", "dummy")
    pystray = pytest.importorskip("pystray")

    controller = FaceLockController(
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
        recognizer=_FakeRecognizer(),  # type: ignore[arg-type]
        locker=_FakeLocker(),
        camera_factory=lambda _idx: _FakeCamera(),
        annotate_preview=False,
    )
    controller.update_config({"language": "en"})
    try:
        tray = FaceLockTray(controller, "http://127.0.0.1:8765", pystray_module=pystray)
        menu = tray.build_menu()
        assert isinstance(menu, pystray.Menu)
        # Evaluate dynamic labels and radio checked callbacks via real MenuItem descriptors.
        items = list(menu.items)
        assert items[0].text == "FaceLock — PAUSED"
        mode_submenu = next(i.submenu for i in items if i.text == "Protection Mode")
        mode_items = list(mode_submenu.items)
        assert len(mode_items) == 3
        assert mode_items[0].text == "Intruder Guard"
        assert mode_items[0].checked is True
        assert mode_items[1].checked is False

        # Switching to Spanish dynamically updates live pystray menu descriptors.
        controller.update_config({"language": "es"})
        assert items[0].text == "FaceLock — EN PAUSA"
        assert mode_items[0].text == "Guardia de intrusos"
    finally:
        controller.shutdown()
