"""Unit tests for the face-lock CLI and backwards-compatible faceguard.py shim."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from face_lock import cli
from face_lock.config import AppConfig
from face_lock.notifier import NotificationResult
from face_lock.state_machine import GuardMode
from face_lock.storage import save_encodings


def test_cli_parser_supports_all_m2_flags() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "--mode",
            "walk_away",
            "--walk-away-seconds",
            "45",
            "--tolerance",
            "0.5",
            "--interval",
            "0.3",
            "--streak",
            "3",
            "--owner-grace",
            "6.0",
            "--no-preview",
        ]
    )
    assert args.mode == "walk_away"
    assert args.walk_away_seconds == 45.0
    assert args.tolerance == 0.5
    assert args.interval == 0.3
    assert args.streak == 3
    assert args.owner_grace == 6.0
    assert args.no_preview is True


def test_cli_reset_deletes_npz_without_touching_legacy_pkl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    npz_path = tmp_path / "encodings.npz"
    legacy_pkl = tmp_path / ".faceguard_encodings.pkl"
    legacy_pkl.write_bytes(b"not_unpickled")
    save_encodings(np.zeros((1, 128), dtype=np.float64), path=npz_path)

    monkeypatch.setattr(cli, "LEGACY_ENCODINGS_PATH", legacy_pkl)
    rc = cli.main(["--reset", "--encodings", str(npz_path)])
    assert rc == 0
    assert not npz_path.exists()
    assert legacy_pkl.exists()
    out = capsys.readouterr().out
    assert "Deleted" in out
    assert "legacy pickle" in out


def test_cli_test_telegram_success_and_missing_creds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "config.json"
    monkeypatch.delenv("FACEGUARD_TG_TOKEN", raising=False)
    monkeypatch.delenv("FACEGUARD_TG_CHAT_ID", raising=False)
    monkeypatch.setattr(cli, "load_dotenv", lambda env_path=None: None)

    rc_missing = cli.main(["--test-telegram", "--config", str(cfg_path)])
    assert rc_missing == 1
    assert "not configured" in capsys.readouterr().err

    monkeypatch.setenv("FACEGUARD_TG_TOKEN", "123456:TOKEN")
    monkeypatch.setenv("FACEGUARD_TG_CHAT_ID", "987654")
    monkeypatch.setattr(
        cli.TelegramNotifier,
        "send_test_alert",
        lambda self: NotificationResult(sent=True),
    )

    rc_ok = cli.main(["--test-telegram", "--config", str(cfg_path)])
    assert rc_ok == 0
    assert "successfully" in capsys.readouterr().out


def test_cli_monitor_reports_legacy_pkl_migration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    npz_path = tmp_path / "encodings.npz"
    legacy_pkl = tmp_path / ".faceguard_encodings.pkl"
    legacy_pkl.write_bytes(b"legacy")

    monkeypatch.setattr(cli, "DEFAULT_ENCODINGS_PATH", npz_path)
    monkeypatch.setattr(cli, "LEGACY_ENCODINGS_PATH", legacy_pkl)
    monkeypatch.setattr(cli, "load_dotenv", lambda env_path=None: None)

    rc = cli.main(["--encodings", str(npz_path), "--config", str(tmp_path / "config.json")])
    assert rc == 1
    assert "re-enroll" in capsys.readouterr().err


def test_faceguard_shim_delegates_to_face_lock_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    shim_path = Path(__file__).resolve().parents[1] / "faceguard.py"
    spec = importlib.util.spec_from_file_location("faceguard_shim_test", shim_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    called = False

    def fake_cli_main() -> int:
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(cli, "main", fake_cli_main)
    assert mod.main() == 0
    assert called is True


def test_cli_streak_override_applies_to_shoulder_surf_and_banner() -> None:
    parser = cli.build_parser()

    # Default shoulder_surf without --streak uses shoulder_surf_streak=1.
    cfg_default = cli.apply_cli_overrides(
        AppConfig(), parser.parse_args(["--mode", "shoulder_surf"])
    )
    assert cfg_default.mode == GuardMode.SHOULDER_SURF
    assert cfg_default.shoulder_surf_streak == 1
    assert cfg_default.streak_limit == 2
    banner_default = cli.format_startup_banner(
        cfg_default, locker_name="linux", encodings_count=3, telegram_configured=False
    )
    assert "Streak to lock   : 1 frames" in banner_default

    # Explicit --streak in shoulder_surf updates shoulder_surf_streak (not streak_limit).
    cfg_custom = cli.apply_cli_overrides(
        AppConfig(), parser.parse_args(["--mode", "shoulder_surf", "--streak", "3"])
    )
    assert cfg_custom.shoulder_surf_streak == 3
    assert cfg_custom.streak_limit == 2
    banner_custom = cli.format_startup_banner(
        cfg_custom, locker_name="windows", encodings_count=5, telegram_configured=True
    )
    assert "Streak to lock   : 3 frames" in banner_custom

    # Explicit --streak in intruder_guard updates streak_limit (not shoulder_surf_streak).
    cfg_intruder = cli.apply_cli_overrides(
        AppConfig(), parser.parse_args(["--mode", "intruder_guard", "--streak", "4"])
    )
    assert cfg_intruder.streak_limit == 4
    assert cfg_intruder.shoulder_surf_streak == 1
    banner_intruder = cli.format_startup_banner(
        cfg_intruder, locker_name="macos", encodings_count=2, telegram_configured=False
    )
    assert "Streak to lock   : 4 frames" in banner_intruder

    # Walk-away banner displays walk_away_seconds.
    cfg_walk = cli.apply_cli_overrides(
        AppConfig(), parser.parse_args(["--mode", "walk_away", "--walk-away-seconds", "45"])
    )
    banner_walk = cli.format_startup_banner(
        cfg_walk, locker_name="linux", encodings_count=2, telegram_configured=False
    )
    assert "Walk-away timeout: 45.0s" in banner_walk


def test_cli_reset_directory_returns_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """QA-005: --reset pointing at a directory prints a clean stderr error and returns 1."""
    bad_dir = tmp_path / "encodings_dir"
    bad_dir.mkdir()
    rc = cli.main(["--reset", "--encodings", str(bad_dir)])
    assert rc == 1
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err
    assert "directory" in captured.err


def test_cli_test_telegram_passes_resolved_language_to_notifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """P3: CLI --test-telegram passes resolve_language(config.language) to TelegramNotifier."""
    from face_lock.config import save_config

    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(
            telegram_token="123456:AAH_ValidBotToken_1234567890",
            telegram_chat_id="987654",
            language="de",
        ),
        cfg_path,
    )
    monkeypatch.delenv("FACEGUARD_TG_TOKEN", raising=False)
    monkeypatch.delenv("FACEGUARD_TG_CHAT_ID", raising=False)
    monkeypatch.setattr(cli, "load_dotenv", lambda env_path=None: None)

    captured_kwargs: list[dict[str, object]] = []

    class _SpyNotifier:
        def __init__(self, token: str, chat_id: str, **kwargs: object) -> None:
            captured_kwargs.append({"token": token, "chat_id": chat_id, **kwargs})
            self.is_configured = True

        def send_test_alert(self) -> NotificationResult:
            return NotificationResult(sent=True)

    monkeypatch.setattr(cli, "TelegramNotifier", _SpyNotifier)

    rc = cli.main(["--test-telegram", "--config", str(cfg_path)])
    assert rc == 0
    assert "successfully" in capsys.readouterr().out
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["language"] == "de"


def test_cli_version_flag_prints_canonical_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from face_lock import __version__
    from face_lock.app import build_ui_parser

    with pytest.raises(SystemExit) as exc_cli:
        cli.main(["--version"])
    assert exc_cli.value.code == 0
    assert __version__ in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc_ui:
        build_ui_parser().parse_args(["--version"])
    assert exc_ui.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_internal_camera_probe_and_conflict_validation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probed: list[int] = []

    def fake_probe(idx: int) -> int:
        probed.append(idx)
        return 0

    monkeypatch.setattr(cli, "run_internal_camera_probe", fake_probe)
    assert cli.main(["--internal-camera-probe", "2"]) == 0
    assert probed == [2]

    assert cli.main(["--internal-camera-probe", "-1"]) == 2
    assert "must be >= 0" in capsys.readouterr().err

    assert cli.main(["--ui", "--monitor"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_ui_app_port_conflict_exits_cleanly_without_browser_or_tray(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Occupied loopback port exits non-zero with actionable stderr and zero browser/tray leaks."""
    import socket

    from face_lock import app as app_mod

    browser_urls: list[str] = []
    tray_events: list[str] = []

    class _SpyTray:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            tray_events.append("init")

        def run(self) -> None:
            tray_events.append("run")

    monkeypatch.setattr(app_mod, "load_dotenv", lambda: None)
    monkeypatch.setattr(app_mod.webbrowser, "open", lambda url: browser_urls.append(url) or True)
    monkeypatch.setattr(app_mod, "FaceLockTray", _SpyTray)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupier:
        occupier.bind(("127.0.0.1", 0))
        occupier.listen(1)
        occupied_port = occupier.getsockname()[1]

        rc = cli.main(
            [
                "--ui",
                "--port",
                str(occupied_port),
                "--config",
                str(tmp_path / "config.json"),
                "--encodings",
                str(tmp_path / "encodings.npz"),
                "--snapshots-dir",
                str(tmp_path / "snapshots"),
            ]
        )

    captured = capsys.readouterr()
    assert rc == 1
    assert browser_urls == []
    assert tray_events == []
    assert captured.out == ""
    assert f"127.0.0.1:{occupied_port}" in captured.err
    assert "already in use" in captured.err
    assert "--port" in captured.err
    assert "Traceback" not in captured.err


def test_ui_app_handles_windows_bind_conflict_errnos_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Windows WSAEADDRINUSE (10048) and WSAEACCES (10013) produce clean conflict errors."""
    import errno

    from face_lock import app as app_mod

    browser_urls: list[str] = []
    tray_events: list[str] = []

    class _SpyTray:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            tray_events.append("init")

    monkeypatch.setattr(app_mod, "load_dotenv", lambda: None)
    monkeypatch.setattr(app_mod.webbrowser, "open", lambda url: browser_urls.append(url) or True)
    monkeypatch.setattr(app_mod, "FaceLockTray", _SpyTray)

    win_10048 = OSError(10048, "Only one usage of each socket address is normally permitted")
    win_10013 = OSError(errno.EACCES, "An attempt was made to access a socket in a forbidden way")
    win_10013.winerror = 10013  # type: ignore[attr-defined]

    for exc in (win_10048, win_10013):
        def _raise_bind_error(*_args: object, _exc: OSError = exc, **_kwargs: object) -> object:
            raise _exc

        monkeypatch.setattr(app_mod, "create_web_server", _raise_bind_error)
        rc = app_mod.run_ui_app(
            port=8765,
            open_browser=True,
            enable_tray=True,
            config_path=tmp_path / "config.json",
            encodings_path=tmp_path / "encodings.npz",
            snapshots_dir=tmp_path / "snapshots",
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert browser_urls == []
        assert tray_events == []
        assert "127.0.0.1:8765" in captured.err
        assert "already in use" in captured.err
        assert "--port 8766" in captured.err
        assert "Traceback" not in captured.err
