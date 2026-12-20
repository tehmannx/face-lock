"""Unit tests for typed AppConfig JSON persistence and env overrides."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from face_lock.config import (
    ENV_TG_CHAT_ID,
    ENV_TG_TOKEN,
    AppConfig,
    ConfigError,
    load_config,
    load_dotenv,
    save_config,
)
from face_lock.state_machine import GuardMode


def test_config_round_trip_and_posix_perms(tmp_path: Path) -> None:
    cfg_path = tmp_path / "face_lock" / "config.json"
    cfg = AppConfig(
        mode=GuardMode.WALK_AWAY,
        tolerance=0.5,
        interval=0.25,
        streak_limit=3,
        shoulder_surf_streak=2,
        owner_grace=7.5,
        walk_away_seconds=45.0,
        lock_cooldown=20.0,
        max_snapshots=25,
        camera_index=1,
        show_preview=False,
        telegram_token="123456:token_abc",
        telegram_chat_id="999888",
    )

    save_config(cfg, cfg_path)
    assert cfg_path.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600

    loaded = load_config(cfg_path, env={})
    assert loaded == cfg


def test_env_overrides_json_telegram_credentials(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(telegram_token="from_json_token", telegram_chat_id="from_json_chat"),
        cfg_path,
    )

    loaded = load_config(
        cfg_path,
        env={
            ENV_TG_TOKEN: "from_env_token",
            ENV_TG_CHAT_ID: "from_env_chat",
        },
    )
    assert loaded.telegram_token == "from_env_token"
    assert loaded.telegram_chat_id == "from_env_chat"

    # Empty env values do not erase saved JSON credentials.
    loaded_blank_env = load_config(
        cfg_path,
        env={ENV_TG_TOKEN: "   ", ENV_TG_CHAT_ID: ""},
    )
    assert loaded_blank_env.telegram_token == "from_json_token"
    assert loaded_blank_env.telegram_chat_id == "from_json_chat"


def test_redact_secrets_and_unknown_json_keys(tmp_path: Path) -> None:
    cfg = AppConfig(telegram_token="123456:SECRET", telegram_chat_id="42")
    redacted = cfg.to_dict(redact_secrets=True)
    assert redacted["telegram_token"] == "[REDACTED]"

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text('{"mode": "shoulder_surf", "future_m3_theme": "dark"}\n', encoding="utf-8")
    loaded = load_config(cfg_path, env={})
    assert loaded.mode == GuardMode.SHOULDER_SURF


def test_invalid_config_raises_config_error(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_json, env={})

    with pytest.raises(ConfigError):
        AppConfig(mode="nonexistent")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        AppConfig(tolerance=0.0)
    with pytest.raises(ConfigError):
        AppConfig(max_snapshots=0)
    with pytest.raises(ConfigError):
        AppConfig(streak_limit=True)  # type: ignore[arg-type]


def test_load_dotenv_preserves_existing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        '# comment\nFACEGUARD_TG_TOKEN="dotenv_token"\nFACEGUARD_TG_CHAT_ID=111222\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("FACEGUARD_TG_TOKEN", "already_set")
    monkeypatch.delenv("FACEGUARD_TG_CHAT_ID", raising=False)

    loaded_path = load_dotenv(dotenv)
    assert loaded_path == dotenv
    assert os.environ["FACEGUARD_TG_TOKEN"] == "already_set"
    assert os.environ["FACEGUARD_TG_CHAT_ID"] == "111222"
