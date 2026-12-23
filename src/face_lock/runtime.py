"""Frozen-bundle resource resolution, version lookup, and internal probe helpers."""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

from face_lock._version import __version__ as _CANONICAL_VERSION


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller (or similar) frozen binary."""
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path | None:
    """Return ``Path(sys._MEIPASS)`` when running frozen, otherwise ``None``."""
    if not is_frozen():
        return None
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return None
    return Path(meipass)


def resolve_bundled_resource(*parts: str) -> Path | None:
    """Locate a bundled data resource inside ``sys._MEIPASS`` when running frozen.

    Returns ``None`` when not frozen or if the resource does not exist on disk.
    Rejects empty segments, path separators, or ``..`` traversal components.
    """
    root = bundle_root()
    if root is None or not parts:
        return None

    for part in parts:
        if not part or part in (".", "..") or "/" in part or "\\" in part:
            raise ValueError(f"Invalid bundled resource path component: {part!r}")

    candidate = root.joinpath(*parts)
    try:
        resolved_root = root.resolve()
        resolved_candidate = candidate.resolve()
        resolved_candidate.relative_to(resolved_root)
    except (OSError, ValueError):
        return None

    return resolved_candidate if resolved_candidate.exists() else None


def get_version() -> str:
    """Return the canonical FaceLock version from ``face_lock._version``."""
    if _CANONICAL_VERSION:
        return _CANONICAL_VERSION
    try:
        dist_version = importlib.metadata.version("face-lock")
        if dist_version:
            return dist_version
    except importlib.metadata.PackageNotFoundError:
        pass
    return "0.0.0"


def run_internal_camera_probe(camera_index: int) -> int:
    """Probe whether ``camera_index`` is currently readable via OpenCV.

    Returns ``0`` when a frame can be read and ``1`` otherwise. Designed to run
    in an isolated subprocess (including frozen macOS builds) without importing
    UI, tray, or dlib modules.
    """
    if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
        return 2

    cap = None
    try:
        from face_lock.camera import open_camera

        cap = open_camera(camera_index, allow_fallback=False)
        if cap is None or not cap.isOpened():
            return 1
        ret, _ = cap.read()
        return 0 if ret else 1
    except Exception:
        return 1
    finally:
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()


def run_internal_self_test() -> int:
    """Verify bundled locales, web assets, and ML models load inside this runtime."""
    try:
        import cv2
        import numpy as np
        from PIL import Image

        from face_lock.i18n import SUPPORTED_LANGUAGES, load_translations
        from face_lock.recognizer import FaceRecognizer, load_face_recognition_module
        from face_lock.web.server import _load_static_asset

        en_catalog = load_translations("en")
        if not en_catalog:
            raise RuntimeError("English locale catalog is empty.")
        for lang in SUPPORTED_LANGUAGES:
            catalog = load_translations(lang)
            if set(catalog.keys()) != set(en_catalog.keys()):
                raise RuntimeError(f"Locale key mismatch for {lang!r}.")

        for asset_name in ("index.html", "styles.css", "app.js"):
            raw = _load_static_asset(asset_name)
            if not raw:
                raise RuntimeError(f"Static web asset {asset_name!r} is empty.")

        if importlib.util.find_spec("pystray") is None:
            raise RuntimeError("pystray package is missing from runtime.")

        if sys.platform.startswith("linux"):
            importlib.import_module("Xlib.XK")
            importlib.import_module("Xlib.support.unix_connect")
        elif sys.platform == "win32":
            from cv2_enumerate_cameras import enumerate_cameras  # type: ignore[import-not-found]

            if not callable(enumerate_cameras):
                raise RuntimeError("cv2_enumerate_cameras.enumerate_cameras is not callable.")

        _ = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        _ = cv2.__version__

        fr_mod = load_face_recognition_module()
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = FaceRecognizer().detect_locations_rgb(blank)
        if detections != []:
            raise RuntimeError(f"Expected 0 detections on blank frame, got {detections!r}")

        print(
            f"SELF-TEST OK: FaceLock {get_version()} "
            f"(frozen={is_frozen()}, locales={len(SUPPORTED_LANGUAGES)}, "
            f"face_recognition={getattr(fr_mod, '__version__', 'unknown')})"
        )
        return 0
    except Exception as exc:
        print(f"SELF-TEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
