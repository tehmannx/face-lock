"""Unit tests for the face-lock CLI and backwards-compatible faceguard.py shim."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from face_lock import cli
from face_lock.notifier import NotificationResult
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
