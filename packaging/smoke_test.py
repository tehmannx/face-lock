#!/usr/bin/env python3
"""Post-build smoke test suite for compiled FaceLock standalone bundles.

Verifies against the compiled binary that:
1. ``--version`` and ``--help`` exit 0 with expected output.
2. All 6 locale JSON files, static web assets, and 4 ``face_recognition_models``
   ``.dat`` weight files exist inside the bundle and have full parity.
3. ``--internal-camera-probe 0`` executes cleanly without import crashes.
4. ``--internal-self-test`` loads all 6 locales, static assets, ``pystray``,
   ``PIL``, ``cv2``, ``dlib``, and ``face_recognition`` inside the frozen binary.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REQUIRED_LOCALES: tuple[str, ...] = ("en", "es", "de", "fr", "pt", "it")
REQUIRED_STATIC_ASSETS: tuple[str, ...] = ("index.html", "styles.css", "app.js")
REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "shape_predictor_68_face_landmarks.dat",
    "shape_predictor_5_face_landmarks.dat",
    "dlib_face_recognition_resnet_model_v1.dat",
    "mmod_human_face_detector.dat",
)

_EXTERNAL_ASSET_RE = re.compile(r"(?:src|href)\s*=\s*[\"']https?://", re.IGNORECASE)


def find_bundle_binary(bundle_dir: Path, app_name: str = "FaceLock") -> Path:
    """Locate the compiled FaceLock executable inside ``bundle_dir``."""
    candidates = [
        bundle_dir / f"{app_name}.exe",
        bundle_dir / app_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Compiled executable not found in {bundle_dir} (checked {[c.name for c in candidates]})."
    )


def find_data_root(bundle_dir: Path) -> Path:
    """Locate the PyInstaller data directory (``_internal`` in PyInstaller 6, or root)."""
    internal = bundle_dir / "_internal"
    if internal.is_dir():
        return internal
    return bundle_dir


def verify_bundled_assets(bundle_dir: Path) -> None:
    """Verify locales (6-language parity), static web assets, and dlib model weights on disk."""
    data_root = find_data_root(bundle_dir)

    # 1. Verify all 6 locale JSON files exist and have exact key parity with en.json.
    locales_dir = data_root / "face_lock" / "locales"
    if not locales_dir.is_dir():
        raise AssertionError(f"Bundled locales directory missing: {locales_dir}")

    catalogs: dict[str, dict[str, str]] = {}
    for lang in REQUIRED_LOCALES:
        locale_path = locales_dir / f"{lang}.json"
        if not locale_path.is_file():
            raise AssertionError(f"Missing bundled locale file: {locale_path}")
        parsed = json.loads(locale_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict) or not parsed:
            raise AssertionError(f"Invalid or empty bundled locale file: {locale_path}")
        catalogs[lang] = parsed

    en_keys = set(catalogs["en"].keys())
    for lang, catalog in catalogs.items():
        if set(catalog.keys()) != en_keys:
            raise AssertionError(f"Bundled locale {lang}.json keys do not match en.json.")

    # 2. Verify static web assets exist and preserve offline-only CSP invariants.
    static_dir = data_root / "face_lock" / "web" / "static"
    if not static_dir.is_dir():
        raise AssertionError(f"Bundled web static directory missing: {static_dir}")

    for asset in REQUIRED_STATIC_ASSETS:
        asset_path = static_dir / asset
        if not asset_path.is_file() or asset_path.stat().st_size == 0:
            raise AssertionError(f"Missing or empty static asset: {asset_path}")

    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    if "__FACELOCK_CSRF_TOKEN__" not in index_html:
        raise AssertionError("Bundled index.html is missing CSRF placeholder.")
    if _EXTERNAL_ASSET_RE.search(index_html):
        raise AssertionError("Bundled index.html contains an external URL reference.")

    # 3. Verify all 4 face_recognition_models .dat model weights exist and are non-trivial.
    models_dir = data_root / "face_recognition_models" / "models"
    if not models_dir.is_dir():
        raise AssertionError(f"Bundled face_recognition_models directory missing: {models_dir}")

    for model_file in REQUIRED_MODEL_FILES:
        model_path = models_dir / model_file
        if not model_path.is_file() or model_path.stat().st_size < 1024:
            raise AssertionError(f"Missing or truncated model weight file: {model_path}")


def _run_binary(
    binary: Path,
    args: Sequence[str],
    *,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(binary), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _versions_match(actual: str, expected: str) -> bool:
    """Compare version strings with PEP 440 canonical normalization (when available)."""
    if actual == expected:
        return True
    try:
        from packaging.version import InvalidVersion, Version

        return str(Version(actual)) == str(Version(expected))
    except (ImportError, InvalidVersion):
        return False


def verify_binary_cli(
    binary: Path,
    *,
    expected_version: str | None = None,
) -> None:
    """Execute ``--version``, ``--help``, ``--internal-camera-probe``, and self-test."""
    # 1. --version
    ver_proc = _run_binary(binary, ["--version"], timeout=30.0)
    if ver_proc.returncode != 0:
        raise AssertionError(
            f"--version failed (rc={ver_proc.returncode}): stdout={ver_proc.stdout!r}, "
            f"stderr={ver_proc.stderr!r}"
        )
    version_out = ver_proc.stdout.strip()
    if not version_out.startswith("FaceLock "):
        raise AssertionError(
            f"--version output missing 'FaceLock ' prefix: {ver_proc.stdout!r}"
        )
    if expected_version:
        normalized_expected = (
            expected_version[1:]
            if expected_version.startswith(("v", "V")) and len(expected_version) > 1
            else expected_version
        )
        actual_version = version_out.removeprefix("FaceLock ").strip()
        if not _versions_match(actual_version, normalized_expected):
            raise AssertionError(
                f"--version mismatch: binary reported {actual_version!r} "
                f"(stdout={ver_proc.stdout!r}), expected {normalized_expected!r}"
            )
    print(f"OK [--version]: {version_out}", flush=True)

    # 2. --help
    help_proc = _run_binary(binary, ["--help"], timeout=30.0)
    if help_proc.returncode != 0:
        raise AssertionError(
            f"--help failed (rc={help_proc.returncode}): stderr={help_proc.stderr!r}"
        )
    for flag in ("--enroll", "--monitor", "--reset", "--test-telegram", "--ui", "--version"):
        if flag not in help_proc.stdout:
            raise AssertionError(f"--help output missing expected flag {flag!r}")
    print("OK [--help]: CLI flags verified.", flush=True)

    # 3. --internal-camera-probe (exit 0 when camera readable, 1 when headless/no camera)
    probe_proc = _run_binary(binary, ["--internal-camera-probe", "0"], timeout=30.0)
    if probe_proc.returncode not in (0, 1):
        raise AssertionError(
            f"--internal-camera-probe crashed (rc={probe_proc.returncode}): "
            f"stderr={probe_proc.stderr!r}"
        )
    for crash_marker in ("Traceback (most recent call last)", "ModuleNotFoundError", "ImportError"):
        if crash_marker in probe_proc.stderr:
            raise AssertionError(
                f"--internal-camera-probe hit import/runtime crash: {probe_proc.stderr!r}"
            )
    print(
        f"OK [--internal-camera-probe]: exited cleanly with rc={probe_proc.returncode}.",
        flush=True,
    )

    # 4. --internal-self-test (locales, static assets, pystray, PIL, cv2, dlib, face_recognition)
    self_proc = _run_binary(binary, ["--internal-self-test"], timeout=60.0)
    if self_proc.returncode != 0 or "SELF-TEST OK" not in self_proc.stdout:
        raise AssertionError(
            f"--internal-self-test failed (rc={self_proc.returncode}): "
            f"stdout={self_proc.stdout!r}, stderr={self_proc.stderr!r}"
        )
    print(f"OK [--internal-self-test]: {self_proc.stdout.strip()}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="packaging/smoke_test.py",
        description="Smoke-test a compiled FaceLock PyInstaller --onedir bundle.",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("dist") / "FaceLock",
        help="Path to the compiled --onedir bundle directory (default: dist/FaceLock).",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="Optional explicit path to the compiled FaceLock executable.",
    )
    parser.add_argument(
        "--expected-version",
        default=None,
        help="Optional expected version string to assert in --version output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        bundle_dir = args.bundle_dir.resolve()
        binary = (
            args.binary.resolve() if args.binary is not None else find_bundle_binary(bundle_dir)
        )
        verify_bundled_assets(bundle_dir)
        print(
            f"OK [assets]: all 6 locales, 3 static files, and 4 model weights present in "
            f"{bundle_dir}.",
            flush=True,
        )
        verify_binary_cli(binary, expected_version=args.expected_version)
    except Exception as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        return 1

    print("ALL SMOKE TESTS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
