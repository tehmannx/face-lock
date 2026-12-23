"""Unit tests for frozen-binary runtime compatibility, packaging scripts, and JS hygiene."""

from __future__ import annotations

import importlib.util
import itertools
import json
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from face_lock import config as config_mod
from face_lock import i18n as i18n_mod
from face_lock import recognizer as recognizer_mod
from face_lock import runtime as runtime_mod
from face_lock.web import server as server_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, module_name: str) -> ModuleType:
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frozen_i18n_and_static_assets_resolve_via_meipass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locales_dir = tmp_path / "face_lock" / "locales"
    locales_dir.mkdir(parents=True)
    (locales_dir / "en.json").write_text(
        json.dumps({"greeting": "Hello frozen", "only_en": "Fallback"}),
        encoding="utf-8",
    )
    (locales_dir / "de.json").write_text(
        json.dumps({"greeting": "Hallo eingefroren"}),
        encoding="utf-8",
    )

    static_dir = tmp_path / "face_lock" / "web" / "static"
    static_dir.mkdir(parents=True)
    (static_dir / "index.html").write_text("<html>FROZEN</html>", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    i18n_mod._load_translations_cached.cache_clear()
    try:
        assert runtime_mod.is_frozen() is True
        assert runtime_mod.bundle_root() == tmp_path
        de = i18n_mod.load_translations("de")
        assert de["greeting"] == "Hallo eingefroren"
        assert de["only_en"] == "Fallback"
        assert server_mod._load_static_asset("index.html") == b"<html>FROZEN</html>"

        with pytest.raises(ValueError, match="Invalid static asset"):
            server_mod._load_static_asset("../secret.txt")
        with pytest.raises(ValueError, match="Invalid bundled resource"):
            runtime_mod.resolve_bundled_resource("face_lock", "..", "secret")
    finally:
        i18n_mod._load_translations_cached.cache_clear()


def test_frozen_recognizer_patches_or_shims_face_recognition_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "face_recognition_models" / "models"
    models_dir.mkdir(parents=True)
    for _attr, filename in recognizer_mod._FACE_MODEL_LOCATORS:
        (models_dir / filename).write_bytes(b"DAT" * 512)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    # Case 1: face_recognition_models imports, but its locators return nonexistent paths.
    broken_models = SimpleNamespace(
        pose_predictor_model_location=lambda: "/nonexistent/68.dat",
        pose_predictor_five_point_model_location=lambda: (_ for _ in ()).throw(
            FileNotFoundError("missing")
        ),
        face_recognition_model_location=lambda: "/nonexistent/resnet.dat",
        cnn_face_detector_model_location=lambda: "/nonexistent/mmod.dat",
    )

    def fake_import_broken(name: str):
        if name == "face_recognition_models":
            return broken_models
        return SimpleNamespace(name=name)

    monkeypatch.setattr(recognizer_mod.importlib, "import_module", fake_import_broken)
    fr_mod = recognizer_mod.load_face_recognition_module()
    assert fr_mod.name == "face_recognition"
    assert Path(broken_models.pose_predictor_model_location()).is_file()
    assert Path(broken_models.pose_predictor_five_point_model_location()).is_file()
    assert Path(broken_models.face_recognition_model_location()).is_file()
    assert Path(broken_models.cnn_face_detector_model_location()).is_file()

    # Case 2: face_recognition_models import fails (e.g. pkg_resources error) -> shim from _MEIPASS.
    orig_models_mod = sys.modules.get("face_recognition_models")
    sys.modules.pop("face_recognition_models", None)

    def fake_import_missing_models_pkg(name: str):
        if name == "face_recognition_models":
            raise ModuleNotFoundError("pkg_resources missing")
        return SimpleNamespace(name=name)

    monkeypatch.setattr(recognizer_mod.importlib, "import_module", fake_import_missing_models_pkg)
    try:
        fr_mod2 = recognizer_mod.load_face_recognition_module()
        assert fr_mod2.name == "face_recognition"
        shimmed = sys.modules["face_recognition_models"]
        assert Path(shimmed.face_recognition_model_location()).is_file()

        # Case 3: missing .dat weight in _MEIPASS -> raises FaceEngineImportError loudly.
        (models_dir / "mmod_human_face_detector.dat").unlink()
        with pytest.raises(recognizer_mod.FaceEngineImportError):
            recognizer_mod.load_face_recognition_module()
    finally:
        if orig_models_mod is None:
            sys.modules.pop("face_recognition_models", None)
        else:
            sys.modules["face_recognition_models"] = orig_models_mod


def test_frozen_config_dotenv_candidates_use_executable_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_exe = tmp_path / "FaceLock" / "FaceLock.exe"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    candidates = config_mod._default_dotenv_candidates()
    assert candidates[0] == fake_exe.parent / ".env"
    assert config_mod.DEFAULT_DATA_DIR / ".env" in candidates


def test_entrypoint_defaults_to_ui_and_forwards_cli_flags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _load_script_module("packaging/entrypoint.py", "facelock_entrypoint_test")
    forwarded: list[list[str]] = []

    import face_lock.cli as cli_mod

    def fake_cli_main(argv=None) -> int:
        forwarded.append(list(argv or []))
        return 0

    monkeypatch.setattr(cli_mod, "main", fake_cli_main)

    # No args -> double-click UI default.
    assert entry.main([]) == 0
    assert forwarded[-1] == ["--ui"]

    # UI flags only -> keeps UI default.
    assert entry.main(["--no-tray", "--port", "9100"]) == 0
    assert forwarded[-1] == ["--ui", "--no-tray", "--port", "9100"]

    # CLI mode flags -> forwarded directly without --ui.
    for cli_argv in (
        ["--enroll"],
        ["--monitor", "--no-preview"],
        ["--reset"],
        ["--test-telegram"],
        ["--help"],
    ):
        assert entry.main(cli_argv) == 0
        assert forwarded[-1] == cli_argv

    # --version fast-path prints FaceLock <version> and exits 0.
    assert entry.main(["--version"]) == 0
    out = capsys.readouterr().out
    assert "FaceLock" in out
    assert runtime_mod.get_version() in out

    # --internal-camera-probe fast-path calls run_internal_camera_probe directly.
    probed: list[int] = []
    monkeypatch.setattr(
        runtime_mod,
        "run_internal_camera_probe",
        lambda idx: probed.append(idx) or 0,
    )
    assert entry.main(["--internal-camera-probe", "1"]) == 0
    assert probed == [1]
    assert entry.main(["--internal-camera-probe=4"]) == 0
    assert probed == [1, 4]

    # Invalid probe arguments return 2 cleanly.
    assert entry.main(["--internal-camera-probe"]) == 2
    assert entry.main(["--internal-camera-probe", "abc"]) == 2
    assert entry.main(["--internal-camera-probe", "-2"]) == 2


def test_build_script_command_generation_and_archives(tmp_path: Path) -> None:
    build_mod = _load_script_module("packaging/build.py", "facelock_build_test")

    assert build_mod.archive_filename("1.0.0", platform_name="win32", machine="AMD64") == (
        "face-lock-1.0.0-windows-x86_64.zip"
    )
    assert build_mod.archive_filename("1.0.0", platform_name="linux", machine="x86_64") == (
        "face-lock-1.0.0-linux-x86_64.tar.gz"
    )
    assert build_mod.archive_filename("1.0.0", platform_name="darwin", machine="arm64") == (
        "face-lock-1.0.0-macos-arm64.tar.gz"
    )
    assert build_mod.normalize_version("v1.0.0-rc1") == "1.0.0-rc1"
    with pytest.raises(ValueError, match="Invalid version"):
        build_mod.normalize_version("../evil")

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for name in build_mod.REQUIRED_MODEL_FILES:
        (models_dir / name).write_bytes(b"MODEL" * 300)

    win_cmd = build_mod.build_pyinstaller_command(
        repo_root=REPO_ROOT,
        models_dir=models_dir,
        output_dir=tmp_path / "dist",
        work_dir=tmp_path / "build",
        platform_name="win32",
    )
    assert "--onedir" in win_cmd
    assert "cv2_enumerate_cameras" in win_cmd
    assert "pystray._win32" in win_cmd
    assert any(
        win_cmd[i] == "--collect-submodules" and win_cmd[i + 1] == "cv2_enumerate_cameras"
        for i in range(len(win_cmd) - 1)
    )
    assert any(
        win_cmd[i] == "--collect-binaries" and win_cmd[i + 1] == "cv2_enumerate_cameras"
        for i in range(len(win_cmd) - 1)
    )
    assert not any(
        win_cmd[i] == "--collect-submodules" and win_cmd[i + 1] == "Xlib"
        for i in range(len(win_cmd) - 1)
    )
    assert any(";face_lock/locales" in arg for arg in win_cmd)
    assert any(";face_lock/web/static" in arg for arg in win_cmd)
    assert any(";face_recognition_models/models" in arg for arg in win_cmd)

    unix_cmd = build_mod.build_pyinstaller_command(
        repo_root=REPO_ROOT,
        models_dir=models_dir,
        output_dir=tmp_path / "dist",
        work_dir=tmp_path / "build",
        platform_name="linux",
    )
    assert "cv2_enumerate_cameras" not in unix_cmd
    assert not any(
        unix_cmd[i] in ("--collect-submodules", "--collect-binaries")
        and unix_cmd[i + 1] == "cv2_enumerate_cameras"
        for i in range(len(unix_cmd) - 1)
    )
    assert "pystray._xorg" in unix_cmd
    assert any(
        unix_cmd[i] == "--collect-submodules" and unix_cmd[i + 1] == "Xlib"
        for i in range(len(unix_cmd) - 1)
    )
    assert any(":face_lock/locales" in arg for arg in unix_cmd)

    macos_cmd = build_mod.build_pyinstaller_command(
        repo_root=REPO_ROOT,
        models_dir=models_dir,
        output_dir=tmp_path / "dist",
        work_dir=tmp_path / "build",
        platform_name="darwin",
    )
    assert "pystray._darwin" in macos_cmd
    assert "cv2_enumerate_cameras" not in macos_cmd
    assert not any(
        macos_cmd[i] == "--collect-submodules" and macos_cmd[i + 1] == "Xlib"
        for i in range(len(macos_cmd) - 1)
    )

    # Dry-run succeeds without PyInstaller installed.
    assert build_mod.main(["--dry-run", "--version", "1.0.0-test"]) == 0

    # Archive creation produces valid zip and tar.gz with top-level folder and SHA-256.
    fake_bundle = tmp_path / "dist" / "FaceLock"
    (fake_bundle / "_internal").mkdir(parents=True)
    (fake_bundle / "FaceLock").write_bytes(b"binary")
    (fake_bundle / "_internal" / "data.txt").write_text("hello", encoding="utf-8")

    zip_path, zip_sha = build_mod.create_archive(
        fake_bundle,
        tmp_path / "out" / "face-lock-1.0.0-windows-x86_64.zip",
        root_folder_name="face-lock-1.0.0-windows-x86_64",
        platform_name="win32",
    )
    assert len(zip_sha) == 64
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "face-lock-1.0.0-windows-x86_64/FaceLock" in names
        assert "face-lock-1.0.0-windows-x86_64/_internal/data.txt" in names

    tar_path, tar_sha = build_mod.create_archive(
        fake_bundle,
        tmp_path / "out" / "face-lock-1.0.0-linux-x86_64.tar.gz",
        root_folder_name="face-lock-1.0.0-linux-x86_64",
        platform_name="linux",
    )
    assert len(tar_sha) == 64
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
        assert "face-lock-1.0.0-linux-x86_64/FaceLock" in names
        assert "face-lock-1.0.0-linux-x86_64/_internal/data.txt" in names


def test_tar_gz_archive_is_byte_for_byte_reproducible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two consecutive .tar.gz builds of the same directory yield identical SHA-256 digests."""
    build_mod = _load_script_module("packaging/build.py", "facelock_build_repro_test")

    fake_bundle = tmp_path / "dist" / "FaceLock"
    (fake_bundle / "_internal").mkdir(parents=True)
    (fake_bundle / "FaceLock").write_bytes(b"binary-payload")
    (fake_bundle / "_internal" / "data.txt").write_text("reproducible", encoding="utf-8")

    # Advance wall-clock time between consecutive archive builds and vary output filenames
    # to confirm neither time nor archive path leaks into the gzip header.
    clock_values = itertools.count(1_700_000_001, 1000)
    monkeypatch.setattr(build_mod.gzip.time, "time", lambda: float(next(clock_values)))

    tar_a, sha_a = build_mod.create_archive(
        fake_bundle,
        tmp_path / "out_a" / "first-build.tar.gz",
        root_folder_name="face-lock-1.0.0-linux-x86_64",
        platform_name="linux",
    )
    tar_b, sha_b = build_mod.create_archive(
        fake_bundle,
        tmp_path / "out_b" / "second-build.tar.gz",
        root_folder_name="face-lock-1.0.0-linux-x86_64",
        platform_name="linux",
    )

    assert sha_a == sha_b
    raw_a = tar_a.read_bytes()
    raw_b = tar_b.read_bytes()
    assert raw_a == raw_b
    # Gzip header: magic (2B), method (1B), flags (1B, FNAME bit 0x08 clear), mtime (4B LE).
    assert raw_a[:2] == b"\x1f\x8b"
    assert (raw_a[3] & 0x08) == 0
    assert struct.unpack("<I", raw_a[4:8])[0] == build_mod._FIXED_TAR_MTIME


def test_internal_self_test_imports_linux_xlib_submodules(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On Linux, run_internal_self_test() must actively import Xlib.XK and unix_connect."""
    imported: list[str] = []
    real_import_module = runtime_mod.importlib.import_module

    def recording_import(name: str, package: str | None = None):
        imported.append(name)
        if name in ("Xlib.XK", "Xlib.support.unix_connect"):
            return SimpleNamespace(__name__=name)
        return real_import_module(name, package)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(runtime_mod.importlib, "import_module", recording_import)
    monkeypatch.setattr(
        recognizer_mod,
        "load_face_recognition_module",
        lambda: SimpleNamespace(__version__="1.3.0-test"),
    )
    monkeypatch.setattr(
        recognizer_mod.FaceRecognizer,
        "detect_locations_rgb",
        lambda self, rgb: [],
    )

    assert runtime_mod.run_internal_self_test() == 0
    assert "Xlib.XK" in imported
    assert "Xlib.support.unix_connect" in imported
    assert "SELF-TEST OK" in capsys.readouterr().out

    def missing_xlib_import(name: str, package: str | None = None):
        if name == "Xlib.support.unix_connect":
            raise ModuleNotFoundError("No module named 'Xlib.support.unix_connect'")
        return recording_import(name, package)

    monkeypatch.setattr(runtime_mod.importlib, "import_module", missing_xlib_import)
    assert runtime_mod.run_internal_self_test() == 1
    assert "ModuleNotFoundError" in capsys.readouterr().err


def test_internal_self_test_imports_windows_camera_enumerator(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On Windows, run_internal_self_test() must import cv2_enumerate_cameras.enumerate_cameras."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        recognizer_mod,
        "load_face_recognition_module",
        lambda: SimpleNamespace(__version__="1.3.0-test"),
    )
    monkeypatch.setattr(
        recognizer_mod.FaceRecognizer,
        "detect_locations_rgb",
        lambda self, rgb: [],
    )

    fake_enum_mod = SimpleNamespace(enumerate_cameras=lambda *args, **kwargs: [])
    monkeypatch.setitem(sys.modules, "cv2_enumerate_cameras", fake_enum_mod)
    assert runtime_mod.run_internal_self_test() == 0
    assert "SELF-TEST OK" in capsys.readouterr().out

    # Missing cv2_enumerate_cameras fails the Windows self-test loudly.
    monkeypatch.setitem(sys.modules, "cv2_enumerate_cameras", None)
    assert runtime_mod.run_internal_self_test() == 1
    assert "ModuleNotFoundError" in capsys.readouterr().err


def test_internal_camera_probe_uses_open_camera_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_internal_camera_probe() uses open_camera(..., allow_fallback=False) and releases cap."""
    import face_lock.camera as camera_mod

    calls: list[tuple[int, bool]] = []
    released: list[bool] = []

    class FakeCap:
        def __init__(self, opened: bool, readable: bool) -> None:
            self._opened = opened
            self._readable = readable

        def isOpened(self) -> bool:
            return self._opened

        def read(self):
            return self._readable, (b"frame" if self._readable else None)

        def release(self) -> None:
            released.append(True)

    def fake_open(index: int, *, allow_fallback: bool = True, **_kwargs):
        calls.append((index, allow_fallback))
        return FakeCap(opened=True, readable=(index == 0))

    monkeypatch.setattr(camera_mod, "open_camera", fake_open)

    assert runtime_mod.run_internal_camera_probe(0) == 0
    assert runtime_mod.run_internal_camera_probe(1) == 1
    assert runtime_mod.run_internal_camera_probe(-1) == 2
    assert calls == [(0, False), (1, False)]
    assert len(released) == 2


def test_pyproject_uses_dynamic_single_source_version() -> None:
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in pyproject_text
    assert '[tool.setuptools.dynamic]' in pyproject_text
    assert 'version = {attr = "face_lock._version.__version__"}' in pyproject_text
    assert "\nversion = " not in pyproject_text.split("[tool.setuptools.dynamic]", 1)[0]


def test_smoke_test_expected_version_exact_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke_mod = _load_script_module("packaging/smoke_test.py", "facelock_smoke_ver_test")
    fake_bin = tmp_path / "FaceLock"
    fake_bin.write_bytes(b"")

    def fake_run(binary: Path, args: list[str], *, timeout: float = 30.0):
        flag = args[0]
        if flag == "--version":
            return subprocess.CompletedProcess(
                [str(binary), *args], 0, stdout="FaceLock 1.0.0\n", stderr=""
            )
        if flag == "--help":
            return subprocess.CompletedProcess(
                [str(binary), *args],
                0,
                stdout="--enroll --monitor --reset --test-telegram --ui --version",
                stderr="",
            )
        if flag == "--internal-camera-probe":
            return subprocess.CompletedProcess([str(binary), *args], 1, stdout="", stderr="")
        if flag == "--internal-self-test":
            return subprocess.CompletedProcess(
                [str(binary), *args], 0, stdout="SELF-TEST OK: FaceLock 1.0.0\n", stderr=""
            )
        raise AssertionError(f"Unexpected args: {args}")

    monkeypatch.setattr(smoke_mod, "_run_binary", fake_run)

    # Exact match and v-prefixed tag match both succeed.
    smoke_mod.verify_binary_cli(fake_bin, expected_version="1.0.0")
    smoke_mod.verify_binary_cli(fake_bin, expected_version="v1.0.0")

    # Mismatched version or partial prefix fails loudly.
    with pytest.raises(AssertionError, match="--version mismatch"):
        smoke_mod.verify_binary_cli(fake_bin, expected_version="1.0.1")
    with pytest.raises(AssertionError, match="--version mismatch"):
        smoke_mod.verify_binary_cli(fake_bin, expected_version="1.0")

    # PEP 440 prerelease normalization matches tag `v1.0.0-rc1` with metadata `1.0.0rc1`.
    assert smoke_mod._versions_match("1.0.0rc1", "1.0.0-rc1") is True
    assert smoke_mod._versions_match("1.0.0", "1.0") is False


def test_canonical_version_is_1_0_0() -> None:
    from face_lock import __version__

    assert __version__ == "1.0.0"
    assert runtime_mod.get_version() == __version__


def test_smoke_test_asset_verification(tmp_path: Path) -> None:
    smoke_mod = _load_script_module("packaging/smoke_test.py", "facelock_smoke_test")

    bundle_dir = tmp_path / "FaceLock"
    internal = bundle_dir / "_internal"
    shutil.copytree(REPO_ROOT / "src" / "face_lock" / "locales", internal / "face_lock" / "locales")
    shutil.copytree(
        REPO_ROOT / "src" / "face_lock" / "web" / "static",
        internal / "face_lock" / "web" / "static",
    )
    models_dir = internal / "face_recognition_models" / "models"
    models_dir.mkdir(parents=True)
    for model_name in smoke_mod.REQUIRED_MODEL_FILES:
        (models_dir / model_name).write_bytes(b"W" * 2048)

    smoke_mod.verify_bundled_assets(bundle_dir)

    # Removing a model file fails smoke verification loudly.
    (models_dir / smoke_mod.REQUIRED_MODEL_FILES[0]).unlink()
    with pytest.raises(AssertionError, match="Missing or truncated model"):
        smoke_mod.verify_bundled_assets(bundle_dir)


def test_web_app_js_syntax_and_snapshot_refresh_queue() -> None:
    """PR #5 P2: app.js queues pending snapshot refreshes and passes Node syntax check."""
    app_js = REPO_ROOT / "src" / "face_lock" / "web" / "static" / "app.js"
    source = app_js.read_text(encoding="utf-8")
    assert "pendingSnapshotsRefresh" in source
    assert "snapshotsInFlightPromise" in source

    node_bin = shutil.which("node")
    if node_bin is not None:
        res = subprocess.run([node_bin, "--check", str(app_js)], capture_output=True, text=True)
        assert res.returncode == 0, f"node --check failed: {res.stderr}"
