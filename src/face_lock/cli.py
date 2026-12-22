"""Command-line interface for ``face-lock`` (and backwards-compatible ``faceguard.py``)."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from face_lock.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_ENCODINGS_PATH,
    DEFAULT_SNAPSHOTS_DIR,
    LEGACY_ENCODINGS_PATH,
    AppConfig,
    ConfigError,
    load_config,
    load_dotenv,
)
from face_lock.enrollment import run_cli_enrollment
from face_lock.i18n import resolve_language
from face_lock.lockers import UnsupportedPlatformError, get_screen_locker
from face_lock.monitor import PREVIEW_WIDTH, MonitorEngine, MonitorEvent
from face_lock.notifier import TelegramNotifier
from face_lock.recognizer import FaceEngineImportError, FaceRecognizer
from face_lock.runtime import get_version, run_internal_camera_probe, run_internal_self_test
from face_lock.snapshots import SnapshotStore
from face_lock.state_machine import GuardMode
from face_lock.storage import (
    BiometricStorageError,
    delete_encodings,
    has_legacy_encodings,
    load_encodings,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser supporting all M2 flags."""
    parser = argparse.ArgumentParser(
        prog="face-lock",
        description="FaceLock — local, privacy-first webcam screen locker.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
    )
    parser.add_argument(
        "--monitor",
        action="store_true",
        help="Run CLI monitoring mode (default for face-lock; overrides UI default in bundled app)",
    )
    parser.add_argument(
        "--internal-camera-probe",
        type=int,
        default=None,
        metavar="INDEX",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--internal-self-test",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in GuardMode],
        default=None,
        help="Protection mode: intruder_guard (default), shoulder_surf, or walk_away",
    )
    parser.add_argument(
        "--walk-away-seconds",
        type=float,
        default=None,
        help="Seconds of owner absence before auto-lock in walk_away mode (default 30.0)",
    )
    parser.add_argument(
        "--enroll",
        action="store_true",
        help="Enroll (or re-enroll) your face with strict single-face validation",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete saved face encodings (~/.face_lock/encodings.npz) and exit",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Face match tolerance (default 0.55; lower = stricter)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Seconds between idle camera checks (default 0.2)",
    )
    parser.add_argument(
        "--streak",
        type=int,
        default=None,
        help="Consecutive unknown frames to trigger lock (default 2; 1 in shoulder_surf mode)",
    )
    parser.add_argument(
        "--owner-grace",
        type=float,
        default=None,
        help=(
            "Seconds after last owner sighting during which intruder locks are suppressed "
            "(default 5.0)"
        ),
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Run silently without showing the OpenCV preview window",
    )
    parser.add_argument(
        "--test-telegram",
        action="store_true",
        help="Send a test Telegram alert using configured credentials and exit",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Camera device index (default 0)",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the local 127.0.0.1 web dashboard and system tray app",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Preferred localhost port for --ui mode (default 8765; auto-falls back if busy)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser when launching --ui",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Disable the system tray icon in --ui mode",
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


def _print_event(event: MonitorEvent) -> None:
    prefixes = {
        "snapshot_saved": "  📸",
        "lock_triggered": "  🔒",
        "lock_succeeded": "  ✓ ",
        "lock_failed": "  ⚠ ",
        "lock_cancelled": "  ✋",
        "alert_sent": "  📨",
        "alert_failed": "  ⚠ ",
        "grace_suppressed": "  ⏳",
        "paused_for_unlock": "  ⏸ ",
        "resumed": "  ↺ ",
        "camera_error": "  ⚠ ",
    }
    prefix = prefixes.get(event.kind)
    if prefix is not None:
        print(f"{prefix} {event.message}", flush=True)


def apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    """Apply explicit CLI flag overrides onto ``config`` and validate the result."""
    if args.mode is not None:
        config.mode = GuardMode(args.mode)
    if args.walk_away_seconds is not None:
        config.walk_away_seconds = args.walk_away_seconds
    if args.tolerance is not None:
        config.tolerance = args.tolerance
    if args.interval is not None:
        config.interval = args.interval
    if args.streak is not None:
        if config.mode == GuardMode.SHOULDER_SURF:
            config.shoulder_surf_streak = args.streak
        else:
            config.streak_limit = args.streak
    if args.owner_grace is not None:
        config.owner_grace = args.owner_grace
    if args.camera is not None:
        config.camera_index = args.camera
    if args.no_preview:
        config.show_preview = False

    config.validate()
    return config


def format_startup_banner(
    config: AppConfig,
    *,
    locker_name: str,
    encodings_count: int,
    telegram_configured: bool,
) -> str:
    """Format the CLI startup summary reflecting the active mode's effective thresholds."""
    effective_streak = (
        config.shoulder_surf_streak
        if config.mode == GuardMode.SHOULDER_SURF
        else config.streak_limit
    )
    lines = [
        "",
        "╔══════════════════════════════╗",
        "║    FaceLock — Monitoring     ║",
        "╚══════════════════════════════╝",
        f"  Mode             : {config.mode.value}",
        f"  Screen locker    : {locker_name}",
        f"  Encodings loaded : {encodings_count}",
        f"  Tolerance        : {config.tolerance}  (lower = stricter)",
        f"  Check interval   : {config.interval}s",
        f"  Streak to lock   : {effective_streak} frames",
        f"  Owner grace      : {config.owner_grace}s",
    ]
    if config.mode == GuardMode.WALK_AWAY:
        lines.append(f"  Walk-away timeout: {config.walk_away_seconds}s")
    lines.extend(
        [
            f"  Preview window   : {'yes' if config.show_preview else 'no'}",
            f"  Telegram alerts  : {'configured' if telegram_configured else 'off'}",
            "",
            "Press Ctrl+C to stop.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.internal_camera_probe is not None:
        if args.internal_camera_probe < 0:
            print(
                f"ERROR: --internal-camera-probe index must be >= 0, "
                f"got {args.internal_camera_probe}",
                file=sys.stderr,
            )
            return 2
        return run_internal_camera_probe(args.internal_camera_probe)

    if args.internal_self_test:
        return run_internal_self_test()

    if args.ui and args.monitor:
        print("ERROR: --ui and --monitor cannot be combined.", file=sys.stderr)
        return 2

    load_dotenv()

    if args.ui:
        from face_lock.app import run_ui_app

        return run_ui_app(
            port=args.port,
            open_browser=not args.no_browser,
            enable_tray=not args.no_tray,
            config_path=args.config,
            encodings_path=args.encodings,
            snapshots_dir=args.snapshots_dir,
            camera_override=args.camera,
        )

    if args.reset:
        try:
            removed = delete_encodings(args.encodings)
        except (BiometricStorageError, OSError) as exc:
            print(f"ERROR: Failed to delete encodings at {args.encodings}: {exc}", file=sys.stderr)
            return 1
        if removed:
            print(f"Deleted {args.encodings}")
        else:
            print("Nothing to delete.")
        if has_legacy_encodings(LEGACY_ENCODINGS_PATH):
            print(
                f"Note: legacy pickle file still exists at {LEGACY_ENCODINGS_PATH} "
                "(FaceLock never loads it; you may delete it manually)."
            )
        return 0

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        apply_cli_overrides(config, args)
    except ConfigError as exc:
        print(f"ERROR: Invalid CLI option: {exc}", file=sys.stderr)
        return 1

    if args.test_telegram:
        notifier = TelegramNotifier(
        config.telegram_token,
        config.telegram_chat_id,
        language=resolve_language(config.language),
    )
        if not notifier.is_configured:
            print(
                "ERROR: Telegram credentials not configured. Set FACEGUARD_TG_TOKEN and "
                "FACEGUARD_TG_CHAT_ID in your environment, .env, or ~/.face_lock/config.json.",
                file=sys.stderr,
            )
            return 1
        result = notifier.send_test_alert()
        if result.sent:
            print("✅ Telegram test alert sent successfully.")
            return 0
        print(f"ERROR: Telegram test alert failed: {result.error}", file=sys.stderr)
        return 1

    if args.enroll:
        try:
            run_cli_enrollment(
                encodings_path=args.encodings,
                camera_index=config.camera_index,
            )
        except (FaceEngineImportError, RuntimeError, BiometricStorageError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0

    # Standard monitoring mode
    try:
        known_encodings = load_encodings(
            args.encodings,
            legacy_path=LEGACY_ENCODINGS_PATH if args.encodings == DEFAULT_ENCODINGS_PATH else None,
        )
    except BiometricStorageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    recognizer = FaceRecognizer()
    try:
        recognizer.ensure_ready()
    except FaceEngineImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        locker = get_screen_locker()
    except UnsupportedPlatformError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    snapshot_store = SnapshotStore(
        directory=args.snapshots_dir,
        max_snapshots=config.max_snapshots,
    )
    notifier = TelegramNotifier(
        config.telegram_token,
        config.telegram_chat_id,
        language=resolve_language(config.language),
    )

    engine = MonitorEngine(
        known_encodings,
        config,
        recognizer=recognizer,
        locker=locker,
        snapshot_store=snapshot_store,
        notifier=notifier,
        on_event=_print_event,
        annotate_preview=config.show_preview,
    )

    print(
        format_startup_banner(
            config,
            locker_name=locker.name,
            encodings_count=len(known_encodings),
            telegram_configured=notifier.is_configured,
        )
    )

    engine.start(armed=True)
    window_name = "FaceLock — Monitor"
    window_created = False

    try:
        if config.show_preview:
            import cv2

            while engine.get_status().running:
                frame = engine.get_latest_frame()
                if frame is not None:
                    if not window_created:
                        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
                        window_created = True
                    h, w = frame.shape[:2]
                    resized = cv2.resize(
                        frame,
                        (PREVIEW_WIDTH, max(1, int(h * PREVIEW_WIDTH / w))),
                    )
                    cv2.imshow(window_name, resized)
                if window_created:
                    if cv2.waitKey(30) & 0xFF == ord("q"):
                        break
                else:
                    time.sleep(0.03)
        else:
            while engine.get_status().running:
                time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped. Goodbye.")
    finally:
        engine.stop()
        if window_created:
            import cv2

            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
