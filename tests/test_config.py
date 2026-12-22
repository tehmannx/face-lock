"""Unit tests for typed AppConfig JSON persistence and env overrides."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from face_lock import config as config_mod
from face_lock.config import (
    ENV_TG_CHAT_ID,
    ENV_TG_TOKEN,
    AppConfig,
    ConfigError,
    ensure_private_dir,
    load_config,
    load_config_with_sources,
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

    non_utf8 = tmp_path / "non_utf8.json"
    non_utf8.write_bytes(b"\xff\xfe\x80\x81invalid_utf8")
    with pytest.raises(ConfigError):
        load_config(non_utf8, env={})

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


def test_load_dotenv_allowlists_only_telegram_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "LD_PRELOAD=/tmp/evil.so",
                "PYTHONPATH=/tmp/evil_py",
                "HTTPS_PROXY=http://attacker.example:8080",
                "CUSTOM_UNRELATED_VAR=1",
                'FACEGUARD_TG_TOKEN="safe_token"',
                'FACEGUARD_TG_CHAT_ID="555"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    for key in (
        "LD_PRELOAD",
        "PYTHONPATH",
        "HTTPS_PROXY",
        "CUSTOM_UNRELATED_VAR",
        ENV_TG_TOKEN,
        ENV_TG_CHAT_ID,
    ):
        monkeypatch.delenv(key, raising=False)

    assert load_dotenv(dotenv) == dotenv
    assert os.environ[ENV_TG_TOKEN] == "safe_token"
    assert os.environ[ENV_TG_CHAT_ID] == "555"
    assert "LD_PRELOAD" not in os.environ
    assert "PYTHONPATH" not in os.environ
    assert "HTTPS_PROXY" not in os.environ
    assert "CUSTOM_UNRELATED_VAR" not in os.environ


def test_load_dotenv_survives_binary_or_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary_env = tmp_path / ".env"
    binary_env.write_bytes(b"\xff\xfe\x00\x80invalid_utf8")
    assert load_dotenv(binary_env) is None

    unreadable_env = tmp_path / "unreadable.env"
    unreadable_env.write_text("FACEGUARD_TG_TOKEN=abc\n", encoding="utf-8")

    def raise_perm_error(self, *args, **kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr(Path, "read_text", raise_perm_error)
    assert load_dotenv(unreadable_env) is None


def test_load_dotenv_ignores_cwd_and_prefers_repo_then_user_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "untrusted_cwd"
    cwd_dir.mkdir()
    (cwd_dir / ".env").write_text("FACEGUARD_TG_TOKEN=from_cwd\n", encoding="utf-8")

    user_dir = tmp_path / "home_face_lock"
    user_dir.mkdir()
    user_env = user_dir / ".env"
    user_env.write_text("FACEGUARD_TG_TOKEN=from_user_dir\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    monkeypatch.delenv(ENV_TG_TOKEN, raising=False)
    monkeypatch.setattr(
        config_mod,
        "_default_dotenv_candidates",
        lambda: [tmp_path / "missing_repo" / ".env", user_env],
    )

    loaded = load_dotenv()
    assert loaded == user_env
    assert os.environ[ENV_TG_TOKEN] == "from_user_dir"


def test_ensure_private_dir_secures_newly_created_parent_and_child(tmp_path: Path) -> None:
    parent_dir = tmp_path / ".face_lock"
    snapshots_dir = parent_dir / "snapshots"
    assert not parent_dir.exists()

    ensure_private_dir(snapshots_dir)
    assert snapshots_dir.is_dir()

    if os.name == "posix":
        assert stat.S_IMODE(parent_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(snapshots_dir.stat().st_mode) == 0o700


def test_load_dotenv_blank_repo_env_falls_back_to_user_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA-003: Blank values in repo .env must not mask real credentials in ~/.face_lock/.env."""
    repo_env = tmp_path / "repo.env"
    repo_env.write_text('FACEGUARD_TG_TOKEN="   "\nFACEGUARD_TG_CHAT_ID=\n', encoding="utf-8")

    user_env = tmp_path / "user.env"
    user_env.write_text(
        'FACEGUARD_TG_TOKEN="real_user_token"\nFACEGUARD_TG_CHAT_ID="987654"\n',
        encoding="utf-8",
    )

    monkeypatch.delenv(ENV_TG_TOKEN, raising=False)
    monkeypatch.delenv(ENV_TG_CHAT_ID, raising=False)
    monkeypatch.setattr(
        config_mod,
        "_default_dotenv_candidates",
        lambda: [repo_env, user_env],
    )

    load_dotenv()
    assert os.environ[ENV_TG_TOKEN] == "real_user_token"
    assert os.environ[ENV_TG_CHAT_ID] == "987654"


def test_load_config_with_sources_separates_persisted_json_and_env_overrides(
    tmp_path: Path,
) -> None:
    """QA-002: load_config_with_sources tracks persisted JSON Telegram fields vs env overrides."""
    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(telegram_token="json_token", telegram_chat_id="json_chat"),
        cfg_path,
    )

    with_env = load_config_with_sources(
        cfg_path,
        env={ENV_TG_TOKEN: "env_token", ENV_TG_CHAT_ID: "env_chat"},
    )
    assert with_env.config.telegram_token == "env_token"
    assert with_env.config.telegram_chat_id == "env_chat"
    assert with_env.persisted_telegram_token == "json_token"
    assert with_env.persisted_telegram_chat_id == "json_chat"
    assert with_env.tg_token_from_env is True
    assert with_env.tg_chat_id_from_env is True

    no_env = load_config_with_sources(cfg_path, env={})
    assert no_env.config.telegram_token == "json_token"
    assert no_env.config.telegram_chat_id == "json_chat"
    assert no_env.persisted_telegram_token == "json_token"
    assert no_env.persisted_telegram_chat_id == "json_chat"
    assert no_env.tg_token_from_env is False
    assert no_env.tg_chat_id_from_env is False
