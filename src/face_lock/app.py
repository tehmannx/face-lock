"""Desktop UI + system tray application lifecycle entrypoint (``face-lock-ui``)."""

from __future__ import annotations

import argparse
import errno
import logging
import signal
import sys
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from face_lock.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_ENCODINGS_PATH,
    DEFAULT_SNAPSHOTS_DIR,
    ConfigError,
    load_dotenv,
)
from face_lock.runtime import get_version
from face_lock.tray import FaceLockTray
from face_lock.web.controller import FaceLockController
from face_lock.web.server import create_web_server

logger = logging.getLogger(__name__)

_PORT_CONFLICT_ERRNOS: frozenset[int] = frozenset(
    {
        errno.EADDRINUSE,
        getattr(errno, "WSAEADDRINUSE", 10048),
        getattr(errno, "WSAEACCES", 10013),
        10048,
        10013,
    }
)


def _is_port_conflict_error(exc: OSError) -> bool:
    """Return True when ``exc`` indicates an address/port-in-use bind failure."""
    winerror = getattr(exc, "winerror", None)
    return exc.errno in _PORT_CONFLICT_ERRNOS or winerror in _PORT_CONFLICT_ERRNOS


def build_ui_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``face-lock-ui``."""
    parser = argparse.ArgumentParser(
        prog="face-lock-ui",
        description="FaceLock — local 127.0.0.1 web dashboard and system tray app.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Localhost port for the web dashboard (default 8765; use 0 for an ephemeral port)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the dashboard in a browser window",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Run without the system tray icon (headless / terminal mode)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Camera device index override (default from config.json or 0)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to JSON config file (default {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--encodings",
        type=Path,
        default=DEFAULT_ENCODINGS_PATH,
        help=f"Path to .npz encodings file (default {DEFAULT_ENCODINGS_PATH})",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=DEFAULT_SNAPSHOTS_DIR,
        help=f"Directory for intruder snapshots (default {DEFAULT_SNAPSHOTS_DIR})",
    )
    return parser


def run_ui_app(
    *,
    port: int = 8765,
    open_browser: bool = True,
    enable_tray: bool = True,
    config_path: Path = DEFAULT_CONFIG_PATH,
    encodings_path: Path = DEFAULT_ENCODINGS_PATH,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    camera_override: int | None = None,
) -> int:
    """Launch the local 127.0.0.1 web server and optional system tray cleanly."""
    load_dotenv()

    shutdown_event = threading.Event()
    tray_ref: list[FaceLockTray] = []

    def _on_status_change() -> None:
        try:
            tray = tray_ref[0]
        except IndexError:
            return
        tray.refresh()

    try:
        controller = FaceLockController(
            config_path=config_path,
            encodings_path=encodings_path,
            snapshots_dir=snapshots_dir,
            camera_override=camera_override,
            on_status_change=_on_status_change,
        )
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        server = create_web_server(controller, port=port)
    except (OSError, ValueError) as exc:
        if isinstance(exc, OSError) and _is_port_conflict_error(exc):
            suggested_port = 8766 if port in (0, 8765, 65535) else port + 1
            print(
                f"ERROR: Cannot start FaceLock because 127.0.0.1:{port} is already in use "
                "by another FaceLock instance or application. "
                f"Close it or pass --port <other_port> (e.g. --port {suggested_port}).",
                file=sys.stderr,
            )
        else:
            print(f"ERROR: Failed to start local web server: {exc}", file=sys.stderr)
        controller.shutdown()
        return 1

    server_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.25},
        name="face-lock-http",
        daemon=True,
    )
    server_thread.start()

    print(f"FaceLock dashboard running at {server.base_url} (127.0.0.1 only)", flush=True)

    if open_browser:
        try:
            webbrowser.open(server.base_url)
        except Exception:
            logger.debug("Could not open browser automatically.", exc_info=True)

    def _request_shutdown(*_args: object) -> None:
        if shutdown_event.is_set():
            return
        shutdown_event.set()
        try:
            tray = tray_ref[0]
        except IndexError:
            return
        tray.stop()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = (
        signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    )
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _request_shutdown)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _request_shutdown)

    try:
        tray_started = False
        if enable_tray:
            tray = FaceLockTray(
                controller,
                server.base_url,
                on_quit=_request_shutdown,
            )
            tray_ref.append(tray)
            try:
                tray.run()
                tray_started = True
            except Exception as exc:
                tray_ref.clear()
                logger.warning(
                    "System tray unavailable (%s: %s); falling back to headless mode.",
                    type(exc).__name__,
                    exc,
                )
                print(
                    f"Note: system tray unavailable ({type(exc).__name__}); "
                    "running in headless mode. Press Ctrl+C to quit.",
                    flush=True,
                )

        if not tray_started:
            if not enable_tray:
                print("Running without system tray (--no-tray). Press Ctrl+C to quit.", flush=True)
            while not shutdown_event.wait(0.25):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, prev_sigint)
            if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=3.0)
        controller.shutdown()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for ``face-lock-ui``."""
    parser = build_ui_parser()
    args = parser.parse_args(argv)
    return run_ui_app(
        port=args.port,
        open_browser=not args.no_browser,
        enable_tray=not args.no_tray,
        config_path=args.config,
        encodings_path=args.encodings,
        snapshots_dir=args.snapshots_dir,
        camera_override=args.camera,
    )


if __name__ == "__main__":
    raise SystemExit(main())
