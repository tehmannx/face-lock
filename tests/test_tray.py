"""Unit tests for programmatic Pillow tray icons and mocked pystray menu callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_lock.lockers import LockResult
from face_lock.state_machine import GuardMode
from face_lock.storage import save_encodings
from face_lock.tray import (
    CTRL_BREAK_EVENT,
    CTRL_C_EVENT,
    CTRL_CLOSE_EVENT,
    FaceLockTray,
    _windows_console_ctrl_handler,
    render_tray_icon,
)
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


def test_windows_console_ctrl_handler_registers_invokes_stop_and_unregisters() -> None:
    calls: list[tuple[Any, bool]] = []
    stop_calls: list[str] = []

    class _FakeKernel32:
        def SetConsoleCtrlHandler(self, handler: Any, add: bool) -> int:
            calls.append((handler, bool(add)))
            return 1

    def fake_functype(_restype: Any, *_argtypes: Any):
        return lambda fn: fn

    with _windows_console_ctrl_handler(
        lambda: stop_calls.append("stop"),
        platform_name="win32",
        kernel32=_FakeKernel32(),
        functype_factory=fake_functype,
    ):
        assert len(calls) == 1
        registered_handler, was_added = calls[0]
        assert was_added is True

        # CTRL_C_EVENT, CTRL_BREAK_EVENT, and CTRL_CLOSE_EVENT invoke stop and return True.
        assert registered_handler(CTRL_C_EVENT) is True
        assert registered_handler(CTRL_BREAK_EVENT) is True
        assert registered_handler(CTRL_CLOSE_EVENT) is True
        assert stop_calls == ["stop", "stop", "stop"]

        # Unhandled events (e.g. CTRL_LOGOFF_EVENT = 5) return False without invoking stop.
        assert registered_handler(5) is False
        assert len(stop_calls) == 3

    # Unregistered with the exact same handler reference in finally.
    assert len(calls) == 2
    assert calls[1] == (calls[0][0], False)


def test_windows_console_ctrl_handler_unregisters_on_exception_and_noop_on_linux() -> None:
    calls: list[tuple[Any, bool]] = []

    class _FakeKernel32:
        def SetConsoleCtrlHandler(self, handler: Any, add: bool) -> int:
            calls.append((handler, bool(add)))
            return 1

    # Non-Windows platform is a clean no-op.
    with _windows_console_ctrl_handler(
        lambda: None,
        platform_name="linux",
        kernel32=_FakeKernel32(),
        functype_factory=lambda *_a: (lambda fn: fn),
    ):
        pass
    assert calls == []

    # Exception inside tray loop still unregisters the handler in finally.
    with (
        pytest.raises(RuntimeError, match="tray boom"),
        _windows_console_ctrl_handler(
            lambda: None,
            platform_name="win32",
            kernel32=_FakeKernel32(),
            functype_factory=lambda *_a: (lambda fn: fn),
        ),
    ):
        raise RuntimeError("tray boom")

    assert len(calls) == 2
    assert calls[0][1] is True
    assert calls[1] == (calls[0][0], False)


def test_tray_run_handles_ctrl_c_via_windows_console_handler_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated Windows CTRL_C_EVENT during icon.run() stops tray and invokes on_quit once."""
    import face_lock.tray as tray_mod

    registered: list[Any] = []
    unregistered: list[Any] = []
    quit_count = [0]

    class _FakeKernel32:
        def SetConsoleCtrlHandler(self, handler: Any, add: bool) -> int:
            if add:
                registered.append(handler)
            else:
                unregistered.append(handler)
            return 1

    class _CtrlCIcon(_FakeIcon):
        def run(self) -> None:
            self.ran = True
            assert len(registered) == 1
            # Simulate user pressing Ctrl+C twice while blocked in Win32 GetMessageW().
            assert registered[0](CTRL_C_EVENT) is True
            assert registered[0](CTRL_C_EVENT) is True

    class _CtrlCPystray(_FakePystray):
        Icon = _CtrlCIcon

    orig_ctx = tray_mod._windows_console_ctrl_handler
    monkeypatch.setattr(
        tray_mod,
        "_windows_console_ctrl_handler",
        lambda on_ctrl: orig_ctx(
            on_ctrl,
            platform_name="win32",
            kernel32=_FakeKernel32(),
            functype_factory=lambda *_a: (lambda fn: fn),
        ),
    )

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
        tray = FaceLockTray(
            controller,
            "http://127.0.0.1:8765",
            on_quit=lambda: quit_count.__setitem__(0, quit_count[0] + 1),
            pystray_module=_CtrlCPystray,
        )
        tray.run()
        assert tray._icon.ran is True
        assert tray._icon.stopped is True
        assert quit_count[0] == 1
        assert unregistered == registered
    finally:
        controller.shutdown()


def test_run_ui_app_clears_tray_ref_when_tray_run_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-007: When tray.run() fails, run_ui_app clears tray_ref so refresh()/stop() stop firing."""
    import threading

    from face_lock import app as app_mod

    refresh_calls: list[str] = []
    stop_calls: list[str] = []
    created_controller: list[FaceLockController] = []
    quit_callbacks: list[Any] = []
    driver_errors: list[BaseException] = []
    driver_holder: list[threading.Thread] = []
    headless_entered = threading.Event()

    class _FailingTray:
        def __init__(self, controller: Any, url: str, on_quit: Any = None) -> None:
            if on_quit is not None:
                quit_callbacks.append(on_quit)

        def run(self) -> None:
            raise RuntimeError("No X11 display available")

        def refresh(self) -> None:
            refresh_calls.append("refresh")

        def stop(self) -> None:
            stop_calls.append("stop")

    orig_controller_cls = app_mod.FaceLockController

    def fake_controller(*args: Any, **kwargs: Any) -> FaceLockController:
        kwargs["recognizer"] = _FakeRecognizer()
        kwargs["locker"] = _FakeLocker()
        kwargs["camera_factory"] = lambda _idx: _FakeCamera()
        kwargs["annotate_preview"] = False
        ctrl = orig_controller_cls(*args, **kwargs)
        created_controller.append(ctrl)
        return ctrl

    def trigger_status_and_shutdown() -> None:
        try:
            ctrl = created_controller[0]
            # Invoke status listener both synchronously and via async controller update.
            assert ctrl._on_status_change is not None
            ctrl._on_status_change()
            ctrl.update_config({"language": "fr"})
            assert quit_callbacks
        except BaseException as exc:
            driver_errors.append(exc)
        finally:
            # Always trigger _request_shutdown so run_ui_app() can never hang on failure.
            if quit_callbacks:
                quit_callbacks[0]()

    orig_warning = app_mod.logger.warning

    def spy_warning(msg: str, *args: Any, **kwargs: Any) -> None:
        orig_warning(msg, *args, **kwargs)
        if "falling back to headless mode" in msg and not headless_entered.is_set():
            headless_entered.set()
            driver = threading.Thread(target=trigger_status_and_shutdown, daemon=True)
            driver_holder.append(driver)
            driver.start()

    monkeypatch.setattr(app_mod, "load_dotenv", lambda: None)
    monkeypatch.setattr(app_mod, "FaceLockTray", _FailingTray)
    monkeypatch.setattr(app_mod, "FaceLockController", fake_controller)
    monkeypatch.setattr(app_mod.logger, "warning", spy_warning)

    rc = app_mod.run_ui_app(
        port=0,
        open_browser=False,
        enable_tray=True,
        config_path=tmp_path / "config.json",
        encodings_path=tmp_path / "encodings.npz",
        snapshots_dir=tmp_path / "snapshots",
    )
    assert driver_holder, "Expected headless fallback warning to launch driver thread"
    driver_holder[0].join(timeout=5.0)
    assert not driver_holder[0].is_alive()

    if driver_errors:
        raise driver_errors[0]

    assert rc == 0
    assert headless_entered.is_set()
    assert refresh_calls == []
    assert stop_calls == []


def test_tray_allows_disarm_from_camera_error_state() -> None:
    """QA-001: Tray offers Stop Protection and disarms cleanly during camera_error."""
    calls: list[str] = []

    class _CameraErrorController:
        def get_resolved_language(self) -> str:
            return "en"

        def get_status(self) -> dict[str, Any]:
            return {
                "state": "camera_error",
                "armed": False,
                "running": True,
                "camera_state": "error",
                "mode": "intruder_guard",
            }

        def arm(self) -> dict[str, Any]:
            calls.append("arm")
            return self.get_status()

        def disarm(self) -> dict[str, Any]:
            calls.append("disarm")
            return {"state": "disarmed", "armed": False}

    tray = FaceLockTray(
        _CameraErrorController(),  # type: ignore[arg-type]
        "http://127.0.0.1:8765",
        pystray_module=_FakePystray,
    )
    tray.build_icon()

    assert tray.toggle_arm_label() == "Stop Protection"
    tray.handle_toggle_arm()
    assert calls == ["disarm"]
    assert tray._icon.updated_menu == 1
