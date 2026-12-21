#!/usr/bin/env python3
"""Backwards-compatible CLI entrypoint delegating to ``face_lock.cli.main``."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    """Invoke the packaged ``face_lock`` CLI, supporting direct repo execution."""
    try:
        from face_lock.cli import main as cli_main
    except ModuleNotFoundError:
        src_dir = Path(__file__).resolve().parent / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from face_lock.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
