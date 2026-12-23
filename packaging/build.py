#!/usr/bin/env python3
"""Reproducible PyInstaller ``--onedir`` standalone builder for FaceLock.

Bundles the double-click desktop UI + CLI entrypoint along with:
- ``src/face_lock/locales/*.json`` (all 6 supported locales)
- ``src/face_lock/web/static/*`` (local-only dark UI assets)
- ``face_recognition_models`` ``.dat`` model weights (68-pt, 5-pt, ResNet, MMOD)
- Required hidden imports (``dlib``, ``face_recognition``, ``cv2``, ``PIL``,
  ``pystray``, and ``cv2_enumerate_cameras`` on Windows)

Packages the resulting ``--onedir`` bundle into a clean platform archive:
- Windows: ``face-lock-<version>-windows-<arch>.zip``
- Unix (Linux/macOS): ``face-lock-<version>-<os>-<arch>.tar.gz``
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import importlib.util
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import warnings
import zipfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
ENTRYPOINT_PATH: Path = REPO_ROOT / "packaging" / "entrypoint.py"

REQUIRED_LOCALES: tuple[str, ...] = ("en", "es", "de", "fr", "pt", "it")
REQUIRED_STATIC_ASSETS: tuple[str, ...] = ("index.html", "styles.css", "app.js")
REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "shape_predictor_68_face_landmarks.dat",
    "shape_predictor_5_face_landmarks.dat",
    "dlib_face_recognition_resnet_model_v1.dat",
    "mmod_human_face_detector.dat",
)

_VERSION_RE = re.compile(r"\A[0-9A-Za-z][0-9A-Za-z._-]{0,63}\Z")
_FIXED_ZIP_DATE_TIME: tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)
_FIXED_TAR_MTIME: int = 1767225600  # 2026-01-01T00:00:00Z


def _ensure_src_importable() -> None:
    if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))


def normalize_os_tag(platform_name: str | None = None) -> str:
    """Return a clean lowercase OS identifier (``windows``, ``macos``, ``linux``)."""
    plat = (sys.platform if platform_name is None else platform_name).lower()
    if plat == "win32" or plat.startswith("windows"):
        return "windows"
    if plat == "darwin" or plat.startswith("macos"):
        return "macos"
    if plat.startswith("linux"):
        return "linux"
    return re.sub(r"[^a-z0-9_-]+", "", plat) or "unknown"


def normalize_arch_tag(machine: str | None = None) -> str:
    """Return a normalized CPU architecture label (``x86_64``, ``arm64``, ...)."""
    raw = (platform.machine() if machine is None else machine).strip().lower()
    mapping = {
        "amd64": "x86_64",
        "x64": "x86_64",
        "x86_64": "x86_64",
        "arm64": "arm64",
        "aarch64": "arm64",
        "i386": "x86",
        "i686": "x86",
        "x86": "x86",
    }
    if raw in mapping:
        return mapping[raw]
    cleaned = re.sub(r"[^a-z0-9_]+", "", raw)
    return cleaned or "unknown"


def normalize_version(raw: str | None = None) -> str:
    """Normalize and strictly validate a release version label."""
    if raw is None or not raw.strip():
        _ensure_src_importable()
        from face_lock.runtime import get_version

        candidate = get_version()
    else:
        candidate = raw.strip()
        if candidate.startswith(("v", "V")) and len(candidate) > 1:
            candidate = candidate[1:]

    if not _VERSION_RE.fullmatch(candidate):
        raise ValueError(
            f"Invalid version string {raw!r}; expected alphanumerics with optional . _ -"
        )
    return candidate


def archive_filename(
    version: str,
    *,
    platform_name: str | None = None,
    machine: str | None = None,
) -> str:
    """Build the canonical platform archive filename."""
    os_tag = normalize_os_tag(platform_name)
    arch_tag = normalize_arch_tag(machine)
    ext = ".zip" if os_tag == "windows" else ".tar.gz"
    return f"face-lock-{version}-{os_tag}-{arch_tag}{ext}"


def locate_face_recognition_models_dir() -> Path:
    """Locate and verify the installed ``face_recognition_models/models`` directory."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"pkg_resources is deprecated.*",
                category=UserWarning,
            )
            mod = importlib.import_module("face_recognition_models")
    except Exception as exc:
        raise RuntimeError(
            "Cannot locate `face_recognition_models`. Install dependencies first "
            f"(including `setuptools<81`). Original error: {type(exc).__name__}: {exc}"
        ) from exc

    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        raise RuntimeError("`face_recognition_models.__file__` is not set.")

    models_dir = Path(mod_file).resolve().parent / "models"
    if not models_dir.is_dir():
        raise RuntimeError(f"Expected models directory does not exist: {models_dir}")

    missing = [name for name in REQUIRED_MODEL_FILES if not (models_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing face_recognition_models .dat files in {models_dir}: {missing}")
    return models_dir


def verify_source_assets(repo_root: Path = REPO_ROOT) -> tuple[Path, Path]:
    """Verify all required locale JSON files and static web assets exist in ``repo_root``."""
    locales_dir = repo_root / "src" / "face_lock" / "locales"
    static_dir = repo_root / "src" / "face_lock" / "web" / "static"

    missing_locales = [
        f"{lang}.json" for lang in REQUIRED_LOCALES if not (locales_dir / f"{lang}.json").is_file()
    ]
    if missing_locales:
        raise RuntimeError(f"Missing locale files in {locales_dir}: {missing_locales}")

    missing_static = [
        name for name in REQUIRED_STATIC_ASSETS if not (static_dir / name).is_file()
    ]
    if missing_static:
        raise RuntimeError(f"Missing static web assets in {static_dir}: {missing_static}")

    return locales_dir, static_dir


def collect_data_specs(
    repo_root: Path,
    models_dir: Path,
    *,
    platform_name: str | None = None,
) -> list[str]:
    """Return ``--add-data`` ``SRC<sep>DEST`` specs formatted for the target OS."""
    locales_dir, static_dir = verify_source_assets(repo_root)
    sep = ";" if normalize_os_tag(platform_name) == "windows" else ":"
    return [
        f"{locales_dir}{sep}face_lock/locales",
        f"{static_dir}{sep}face_lock/web/static",
        f"{models_dir}{sep}face_recognition_models/models",
    ]


def collect_hidden_imports(platform_name: str | None = None) -> list[str]:
    """Return explicit hidden imports required for frozen FaceLock execution."""
    os_tag = normalize_os_tag(platform_name)
    imports = [
        "dlib",
        "face_recognition",
        "face_recognition.api",
        "face_recognition_models",
        "pkg_resources",
        "cv2",
        "numpy",
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
        "pystray",
    ]
    if os_tag == "windows":
        imports.extend(["pystray._win32", "cv2_enumerate_cameras"])
    elif os_tag == "macos":
        imports.extend(["pystray._darwin"])
    elif os_tag == "linux":
        imports.extend(["pystray._xorg", "pystray._appindicator", "pystray._gtk", "Xlib"])
    return imports


def build_pyinstaller_command(
    *,
    repo_root: Path = REPO_ROOT,
    models_dir: Path,
    output_dir: Path,
    work_dir: Path,
    app_name: str = "FaceLock",
    python_executable: str | None = None,
    platform_name: str | None = None,
) -> list[str]:
    """Construct the exact PyInstaller ``--onedir`` command line."""
    py_exe = sys.executable if python_executable is None else python_executable
    entrypoint = repo_root / "packaging" / "entrypoint.py"
    if not entrypoint.is_file():
        raise RuntimeError(f"Entrypoint script not found: {entrypoint}")

    cmd: list[str] = [
        py_exe,
        "-m",
        "PyInstaller",
        "--onedir",
        "--noconfirm",
        "--clean",
        "--name",
        app_name,
        "--distpath",
        str(output_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--paths",
        str(repo_root / "src"),
        "--collect-submodules",
        "face_lock",
        "--copy-metadata",
        "face-lock",
        "--copy-metadata",
        "face_recognition_models",
    ]

    os_tag = normalize_os_tag(platform_name)
    if os_tag == "linux":
        cmd.extend(["--collect-submodules", "Xlib"])
    elif os_tag == "windows":
        cmd.extend(
            [
                "--collect-submodules",
                "cv2_enumerate_cameras",
                "--collect-binaries",
                "cv2_enumerate_cameras",
            ]
        )

    for spec in collect_data_specs(repo_root, models_dir, platform_name=platform_name):
        cmd.extend(["--add-data", spec])

    for hidden in collect_hidden_imports(platform_name=platform_name):
        cmd.extend(["--hidden-import", hidden])

    cmd.append(str(entrypoint))
    return cmd


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _iter_bundle_files(bundle_dir: Path) -> list[Path]:
    return sorted(
        (p for p in bundle_dir.rglob("*") if p.is_file() or p.is_symlink()),
        key=lambda p: p.relative_to(bundle_dir).as_posix(),
    )


def create_archive(
    bundle_dir: Path,
    archive_path: Path,
    *,
    root_folder_name: str,
    platform_name: str | None = None,
) -> tuple[Path, str]:
    """Package ``bundle_dir`` into a clean deterministic ``.zip`` or ``.tar.gz`` archive."""
    if not bundle_dir.is_dir():
        raise RuntimeError(f"Bundle directory does not exist: {bundle_dir}")

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    os_tag = normalize_os_tag(platform_name)
    files = _iter_bundle_files(bundle_dir)

    if os_tag == "windows" or archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(
            archive_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as zf:
            for item in files:
                if item.is_symlink() and not item.is_file():
                    continue
                rel = item.relative_to(bundle_dir).as_posix()
                arcname = f"{root_folder_name}/{rel}"
                info = zipfile.ZipInfo(arcname, date_time=_FIXED_ZIP_DATE_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                st_mode = item.stat().st_mode
                info.external_attr = (st_mode & 0xFFFF) << 16
                zf.writestr(info, item.read_bytes())
    else:
        with (
            archive_path.open("wb") as raw_fh,
            gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_fh,
                compresslevel=6,
                mtime=_FIXED_TAR_MTIME,
            ) as gz,
            tarfile.open(mode="w:", fileobj=gz) as tf,
        ):
            for item in files:
                rel = item.relative_to(bundle_dir).as_posix()
                arcname = f"{root_folder_name}/{rel}"
                tinfo = tf.gettarinfo(str(item), arcname=arcname)
                tinfo.uid = 0
                tinfo.gid = 0
                tinfo.uname = ""
                tinfo.gname = ""
                tinfo.mtime = _FIXED_TAR_MTIME
                if item.is_symlink():
                    tf.addfile(tinfo)
                else:
                    with item.open("rb") as fh:
                        tf.addfile(tinfo, fh)

    return archive_path, compute_sha256(archive_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="packaging/build.py",
        description="Build reproducible standalone PyInstaller --onedir bundles for FaceLock.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Release version label for the output archive (defaults to package version).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Output directory for the PyInstaller bundle and platform archive (default: dist/).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "build" / "pyinstaller",
        help="Temporary PyInstaller build/spec directory (default: build/pyinstaller).",
    )
    parser.add_argument(
        "--name",
        default="FaceLock",
        help="Compiled executable and bundle directory name (default: FaceLock).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate assets and print the PyInstaller command and archive path without building.",
    )
    parser.add_argument(
        "--skip-archive",
        action="store_true",
        help="Build the --onedir bundle without creating the platform archive.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        version = normalize_version(args.version)
        models_dir = locate_face_recognition_models_dir()
        output_dir = args.output_dir.resolve()
        work_dir = args.work_dir.resolve()
        cmd = build_pyinstaller_command(
            repo_root=REPO_ROOT,
            models_dir=models_dir,
            output_dir=output_dir,
            work_dir=work_dir,
            app_name=args.name,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    archive_name = archive_filename(version)
    archive_path = output_dir / archive_name
    root_folder = (
        archive_name[:-7]
        if archive_name.endswith(".tar.gz")
        else archive_name[:-4]
        if archive_name.endswith(".zip")
        else args.name
    )

    if args.dry_run:
        print(f"Version     : {version}")
        print(f"Models dir  : {models_dir}")
        print(f"Bundle dir  : {output_dir / args.name}")
        print(f"Archive     : {archive_path}")
        print(f"PyInstaller : {' '.join(cmd)}")
        return 0

    if importlib.util.find_spec("PyInstaller") is None:
        print(
            "ERROR: PyInstaller is not installed in this environment. "
            'Install build dependencies via `pip install -e ".[build]"`.',
            file=sys.stderr,
        )
        return 1

    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building FaceLock {version} standalone bundle ({args.name})...", flush=True)
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if result.returncode != 0:
        print(f"ERROR: PyInstaller exited with status {result.returncode}.", file=sys.stderr)
        return result.returncode

    bundle_dir = output_dir / args.name
    if not bundle_dir.is_dir():
        print(f"ERROR: Expected bundle directory not found: {bundle_dir}", file=sys.stderr)
        return 1

    # Include LICENSE and README.md alongside the standalone binary for clean distribution.
    for doc_name in ("LICENSE", "README.md"):
        src_doc = REPO_ROOT / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, bundle_dir / doc_name)

    if not args.skip_archive:
        created_path, sha256 = create_archive(
            bundle_dir,
            archive_path,
            root_folder_name=root_folder,
        )
        print(f"Archive created : {created_path}", flush=True)
        print(f"SHA-256         : {sha256}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
