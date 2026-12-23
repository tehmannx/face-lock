#!/usr/bin/env python3
"""Standalone packaged entrypoint for FaceLock.

Double-click friendly: launches the local 127.0.0.1 web dashboard and system
tray app when invoked with no CLI mode flags, while forwarding CLI flags
(``--enroll``, ``--monitor``, ``--reset``, ``--test-telegram``, ``--version``,
``--help``, ``--internal-camera-probe``, etc.) cleanly.
"""

from __future__ import annotations

import multiprocessing
import sys
from collections.abc import Sequence
from pathlib import Path

_CLI_MODE_FLAGS: frozenset[str] = frozenset(
    {
        "-h",
        "--help",
        "--version",
        "--enroll",
        "--monitor",
        "--reset",
        "--test-telegram",
        "--mode",
        "--walk-away-seconds",
        "--tolerance",
        "--interval",
        "--streak",
        "--owner-grace",
        "--no-preview",
        "--internal-camera-probe",
        "--internal-self-test",
    }
)


def _ensure_src_on_path() -> None:
    """Support direct invocation from a source checkout without editable install."""
    if getattr(sys, "frozen", False):
        return
    src_dir = Path(__file__).resolve().parents[1] / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _has_cli_mode_flag(argv: Sequence[str]) -> bool:
    for arg in argv:
        flag = arg.split("=", 1)[0]
        if flag in _CLI_MODE_FLAGS:
            return True
    return False


def _extract_internal_camera_probe(argv: Sequence[str]) -> tuple[bool, int | None, str | None]:
    """Detect ``--internal-camera-probe <index>`` early before importing heavy modules."""
    for idx, arg in enumerate(argv):
        if arg == "--internal-camera-probe":
            if idx + 1 >= len(argv):
                return (
                    True,
                    None,
                    "ERROR: --internal-camera-probe requires an integer camera index.",
                )
            raw = argv[idx + 1]
        elif arg.startswith("--internal-camera-probe="):
            raw = arg.split("=", 1)[1]
        else:
            continue

        try:
            cam_idx = int(raw)
        except ValueError:
            return True, None, f"ERROR: invalid camera index for --internal-camera-probe: {raw!r}"
        if cam_idx < 0:
            return (
                True,
                None,
                f"ERROR: --internal-camera-probe index must be >= 0, got {cam_idx}",
            )
        return True, cam_idx, None

    return False, None, None


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the standalone FaceLock binary."""
    multiprocessing.freeze_support()
    _ensure_src_on_path()

    args = list(sys.argv[1:] if argv is None else argv)

    # Fast-path internal camera probe BEFORE loading UI, tray, HTTP server, or dlib.
    is_probe, cam_idx, probe_err = _extract_internal_camera_probe(args)
    if is_probe:
        if probe_err is not None or cam_idx is None:
            print(probe_err or "ERROR: invalid camera probe invocation.", file=sys.stderr)
            return 2
        from face_lock.runtime import run_internal_camera_probe

        return run_internal_camera_probe(cam_idx)

    # Fast-path --version BEFORE loading heavy modules (unless --help is also requested).
    if "--version" in args and "-h" not in args and "--help" not in args:
        from face_lock.runtime import get_version

        print(f"FaceLock {get_version()}")
        return 0

    if "--internal-self-test" in args:
        from face_lock.runtime import run_internal_self_test

        return run_internal_self_test()

    from face_lock.cli import main as cli_main

    if _has_cli_mode_flag(args):
        return cli_main(args)

    # Default to the double-click-friendly UI + system tray app when no CLI mode flag is given.
    forwarded = list(args)
    if "--ui" not in forwarded:
        forwarded = ["--ui", *forwarded]
    return cli_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
