"""Programmatic Pillow tray icon renderer and pystray system-tray integration."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import sys
import threading
import webbrowser
from collections.abc import Callable, Iterator
from typing import Any

from PIL import Image, ImageDraw

from face_lock.i18n import translate
from face_lock.state_machine import GuardMode
from face_lock.web.controller import ControllerError, FaceLockController

logger = logging.getLogger(__name__)

CTRL_C_EVENT: int = 0
CTRL_BREAK_EVENT: int = 1
CTRL_CLOSE_EVENT: int = 2
_HANDLED_WINDOWS_CTRL_EVENTS: frozenset[int] = frozenset(
    {CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT}
)


@contextlib.contextmanager
def _windows_console_ctrl_handler(
    on_ctrl: Callable[[], None],
    *,
    platform_name: str | None = None,
    kernel32: Any = None,
    functype_factory: Any = None,
) -> Iterator[None]:
    """Register a Win32 ``SetConsoleCtrlHandler`` callback while ``pystray`` runs.

    ``pystray.Icon.run()`` blocks the main thread inside Win32 ``GetMessageW()``,
    preventing Python's ``SIGINT`` handler from firing until a UI event arrives.
    Windows invokes console control handlers on a dedicated OS thread, allowing
    ``icon.stop()`` (``WM_QUIT``) to unblock the message loop immediately on Ctrl+C.
    """
    plat = sys.platform if platform_name is None else platform_name
    if plat != "win32":
        yield
        return

    k32 = kernel32
    if k32 is None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            yield
            return
        try:
            k32 = win_dll("kernel32", use_last_error=True)
        except Exception:
            logger.debug("Could not load kernel32 for console control handler.", exc_info=True)
            yield
            return

    set_handler = getattr(k32, "SetConsoleCtrlHandler", None)
    if set_handler is None:
        yield
        return

    factory = (
        functype_factory
        if functype_factory is not None
        else getattr(ctypes, "WINFUNCTYPE", None)
    )
    if factory is None:
        yield
        return

    handler_type = factory(ctypes.c_int, ctypes.c_uint)

    def _console_ctrl_callback(ctrl_type: int) -> bool:
        if int(ctrl_type) not in _HANDLED_WINDOWS_CTRL_EVENTS:
            return False
        try:
            on_ctrl()
        except Exception:
            logger.debug("Ignoring error inside Windows console control handler.", exc_info=True)
        return True

    # Hold a strong reference to c_handler for the entire lifetime of the tray loop.
    c_handler = handler_type(_console_ctrl_callback)

    with contextlib.suppress(Exception):
        if hasattr(set_handler, "argtypes"):
            set_handler.argtypes = [handler_type, ctypes.c_int]
            set_handler.restype = ctypes.c_int

    registered = False
    try:
        registered = bool(set_handler(c_handler, True))
    except Exception:
        logger.debug("SetConsoleCtrlHandler registration failed.", exc_info=True)
        registered = False

    try:
        yield
    finally:
        if registered:
            with contextlib.suppress(Exception):
                set_handler(c_handler, False)

TRAY_COLORS: dict[str, tuple[int, int, int, int]] = {
    "armed": (16, 185, 129, 255),       # Emerald
    "locked": (16, 185, 129, 255),      # Emerald
    "disarmed": (100, 116, 139, 255),   # Slate
    "enrolling": (59, 130, 246, 255),   # Blue
    "camera_error": (239, 68, 68, 255), # Red
    "alert": (245, 158, 11, 255),       # Amber
}

MODE_TRANSLATION_KEYS: tuple[tuple[GuardMode, str], ...] = (
    (GuardMode.INTRUDER_GUARD, "mode.intruder_guard"),
    (GuardMode.SHOULDER_SURF, "mode.shoulder_surf"),
    (GuardMode.WALK_AWAY, "mode.walk_away"),
)


def render_tray_icon(state: str = "disarmed", *, size: int = 64) -> Image.Image:
    """Render a crisp 64x64 RGBA Pillow tray icon with zero external asset files."""
    if size < 16:
        raise ValueError(f"Icon size must be >= 16, got {size!r}")

    accent = TRAY_COLORS.get(state, TRAY_COLORS["disarmed"])
    bg_dark = (15, 23, 42, 255)
    ring_dark = (30, 41, 59, 255)
    white = (248, 250, 252, 255)

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = max(2, size // 16)
    # Outer dark rounded badge with state-colored ring
    draw.rounded_rectangle(
        [pad, pad, size - pad - 1, size - pad - 1],
        radius=size // 4,
        fill=bg_dark,
        outline=accent,
        width=max(2, size // 14),
    )

    # Inner lock shackle + body silhouette
    cx = size // 2
    shackle_r = size // 6
    shackle_top = int(size * 0.24)
    shackle_bottom = int(size * 0.50)
    draw.arc(
        [cx - shackle_r, shackle_top, cx + shackle_r, shackle_bottom],
        start=180,
        end=0,
        fill=white,
        width=max(2, size // 16),
    )

    body_w = int(size * 0.44)
    body_h = int(size * 0.30)
    body_x0 = cx - body_w // 2
    body_y0 = int(size * 0.44)
    draw.rounded_rectangle(
        [body_x0, body_y0, body_x0 + body_w, body_y0 + body_h],
        radius=max(2, size // 16),
        fill=accent,
        outline=ring_dark,
        width=1,
    )

    # Keyhole dot
    dot_r = max(2, size // 18)
    dot_cy = body_y0 + body_h // 2
    draw.ellipse(
        [cx - dot_r, dot_cy - dot_r, cx + dot_r, dot_cy + dot_r],
        fill=bg_dark,
    )

    return img


class FaceLockTray:
    """Manages the cross-platform ``pystray`` system tray icon and menu."""

    def __init__(
        self,
        controller: FaceLockController,
        dashboard_url: str,
        *,
        on_quit: Callable[[], None] | None = None,
        open_url: Callable[[str], Any] | None = None,
        pystray_module: Any = None,
    ) -> None:
        self._controller = controller
        self._dashboard_url = dashboard_url
        self._on_quit = on_quit
        self._open_url = webbrowser.open if open_url is None else open_url
        self._pystray = pystray_module
        self._icon: Any = None
        self._quit_lock = threading.Lock()
        self._quit_dispatched = False

    def _load_pystray(self) -> Any:
        if self._pystray is not None:
            return self._pystray
        import pystray

        self._pystray = pystray
        return pystray

    # ------------------------------------------------------------------
    # Menu callbacks & localized labels (publicly testable)
    # ------------------------------------------------------------------

    def _lang(self) -> str:
        return self._controller.get_resolved_language()

    def status_label(self) -> str:
        st = self._controller.get_status()
        lang = self._lang()
        state = str(st.get("state", "disarmed"))
        state_key = f"status.{state}"
        localized_state = translate(state_key, lang=lang)
        if localized_state == state_key:
            localized_state = state.replace("_", " ").upper()
        return translate("tray.status", lang=lang, status=localized_state)

    def toggle_arm_label(self) -> str:
        st = self._controller.get_status()
        lang = self._lang()
        is_active = bool(st.get("armed") or st.get("state") == "camera_error")
        key = "action.stop_protection" if is_active else "action.start_protection"
        return translate(key, lang=lang)

    def open_dashboard_label(self) -> str:
        return translate("tray.open_dashboard", lang=self._lang())

    def mode_menu_label(self) -> str:
        return translate("tray.protection_mode", lang=self._lang())

    def mode_label(self, mode: GuardMode) -> str:
        return translate(f"mode.{mode.value}", lang=self._lang())

    def quit_label(self) -> str:
        return translate("tray.quit", lang=self._lang())

    def handle_open_dashboard(self, _icon: Any = None, _item: Any = None) -> None:
        try:
            self._open_url(self._dashboard_url)
        except Exception:
            logger.exception("Failed to open dashboard URL %s", self._dashboard_url)

    def handle_toggle_arm(self, _icon: Any = None, _item: Any = None) -> None:
        st = self._controller.get_status()
        try:
            if st.get("armed") or st.get("state") == "camera_error":
                self._controller.disarm()
            else:
                self._controller.arm()
        except ControllerError as exc:
            logger.warning("Tray arm/disarm action declined: %s", exc)
            # If not enrolled yet, open the dashboard so the user can enroll.
            self.handle_open_dashboard()
        finally:
            self.refresh()

    def handle_select_mode(self, mode: GuardMode) -> None:
        try:
            self._controller.set_mode(mode.value)
        except Exception:
            logger.exception("Tray failed to switch mode to %s", mode.value)
        finally:
            self.refresh()

    def is_mode_selected(self, mode: GuardMode) -> bool:
        return self._controller.get_status().get("mode") == mode.value

    def handle_quit(self, icon: Any = None, _item: Any = None) -> None:
        target = icon if icon is not None else self._icon
        with self._quit_lock:
            if self._quit_dispatched:
                return
            self._quit_dispatched = True
        if target is not None:
            try:
                target.stop()
            except Exception:
                logger.debug("Ignoring error while stopping tray icon.", exc_info=True)
        if self._on_quit is not None:
            self._on_quit()

    def _make_mode_action(self, mode: GuardMode) -> Callable[[Any, Any], None]:
        """Return an exact 2-arg ``(icon, item)`` action callback required by pystray."""

        def _action(_icon: Any, _item: Any) -> None:
            self.handle_select_mode(mode)

        return _action

    def _make_mode_checked(self, mode: GuardMode) -> Callable[[Any], bool]:
        """Return an exact 1-arg ``(item)`` checked callback required by pystray."""

        def _checked(_item: Any) -> bool:
            return self.is_mode_selected(mode)

        return _checked

    def _make_mode_text(self, mode: GuardMode) -> Callable[[Any], str]:
        """Return an exact 1-arg ``(item)`` dynamic text callback required by pystray."""

        def _text(_item: Any) -> str:
            return self.mode_label(mode)

        return _text

    def build_menu(self) -> Any:
        pystray = self._load_pystray()
        mode_items = [
            pystray.MenuItem(
                self._make_mode_text(mode),
                self._make_mode_action(mode),
                checked=self._make_mode_checked(mode),
                radio=True,
            )
            for mode, _key in MODE_TRANSLATION_KEYS
        ]
        return pystray.Menu(
            pystray.MenuItem(lambda _item: self.status_label(), None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda _item: self.open_dashboard_label(),
                self.handle_open_dashboard,
                default=True,
            ),
            pystray.MenuItem(lambda _item: self.toggle_arm_label(), self.handle_toggle_arm),
            pystray.MenuItem(lambda _item: self.mode_menu_label(), pystray.Menu(*mode_items)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(lambda _item: self.quit_label(), self.handle_quit),
        )

    def build_icon(self) -> Any:
        pystray = self._load_pystray()
        state = str(self._controller.get_status().get("state", "disarmed"))
        self._icon = pystray.Icon(
            "face-lock",
            render_tray_icon(state),
            "FaceLock",
            menu=self.build_menu(),
        )
        return self._icon

    def refresh(self) -> None:
        """Update the tray icon image and menu labels to match controller state."""
        icon = self._icon
        if icon is None:
            return
        try:
            state = str(self._controller.get_status().get("state", "disarmed"))
            icon.icon = render_tray_icon(state)
            if hasattr(icon, "update_menu"):
                icon.update_menu()
        except Exception:
            logger.debug("Tray refresh skipped.", exc_info=True)

    def run(self) -> None:
        """Start the system tray event loop (blocks until stopped)."""
        with self._quit_lock:
            self._quit_dispatched = False
        icon = self.build_icon()
        with _windows_console_ctrl_handler(lambda: self.handle_quit(icon)):
            icon.run()

    def stop(self) -> None:
        icon = self._icon
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                logger.debug("Ignoring error while stopping tray.", exc_info=True)
