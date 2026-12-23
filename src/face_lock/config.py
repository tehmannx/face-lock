"""Typed application configuration with atomic JSON persistence and env overrides."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from face_lock.i18n import SUPPORTED_LANGUAGES
from face_lock.runtime import is_frozen
from face_lock.state_machine import GuardMode, StateMachineConfig

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR: Path = Path.home() / ".face_lock"
DEFAULT_CONFIG_PATH: Path = DEFAULT_DATA_DIR / "config.json"
DEFAULT_ENCODINGS_PATH: Path = DEFAULT_DATA_DIR / "encodings.npz"
DEFAULT_SNAPSHOTS_DIR: Path = DEFAULT_DATA_DIR / "snapshots"
LEGACY_ENCODINGS_PATH: Path = Path.home() / ".faceguard_encodings.pkl"

ENV_TG_TOKEN = "FACEGUARD_TG_TOKEN"
ENV_TG_CHAT_ID = "FACEGUARD_TG_CHAT_ID"
DOTENV_ALLOWED_KEYS: frozenset[str] = frozenset({ENV_TG_TOKEN, ENV_TG_CHAT_ID})


class ConfigError(ValueError):
    """Raised when configuration data cannot be parsed or fails validation."""


def ensure_private_dir(directory: Path) -> None:
    """Create ``directory`` and any missing parents with ``0o700`` POSIX permissions."""
    missing: list[Path] = []
    current = directory
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent

    for path in reversed(missing):
        path.mkdir(mode=0o700, exist_ok=True)
        if os.name == "posix":
            os.chmod(path, 0o700)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``path`` with ``0o600`` permissions on POSIX."""
    ensure_private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1  # Ownership transferred to file object.
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except BaseException:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _default_dotenv_candidates() -> list[Path]:
    """Return ordered default ``.env`` lookup locations (never searching arbitrary CWD)."""
    candidates: list[Path] = []
    if is_frozen():
        app_env = Path(sys.executable).resolve().parent / ".env"
        candidates.append(app_env)
    else:
        parents = Path(__file__).resolve().parents
        if len(parents) > 2:
            candidates.append(parents[2] / ".env")
    user_env = DEFAULT_DATA_DIR / ".env"
    if user_env not in candidates:
        candidates.append(user_env)
    return candidates


def load_dotenv(env_path: Path | None = None) -> Path | None:
    """Load allowlisted Telegram keys from ``.env`` into ``os.environ`` without overriding.

    Iterates across all existing candidate ``.env`` files in priority order (repo ``.env``
    first, then ``~/.face_lock/.env``), skipping empty values and only setting keys not
    already populated with a non-whitespace value in ``os.environ``.

    Security: only keys in ``DOTENV_ALLOWED_KEYS`` (``FACEGUARD_TG_TOKEN`` and
    ``FACEGUARD_TG_CHAT_ID``) are ever loaded. Arbitrary environment variables
    (e.g. ``LD_PRELOAD``, ``PYTHONPATH``, ``HTTPS_PROXY``) are ignored.
    Unreadable or non-UTF8 files are skipped cleanly without crashing startup.
    """
    candidates = [env_path] if env_path is not None else _default_dotenv_candidates()
    first_loaded: Path | None = None

    for target in candidates:
        if not target.is_file():
            continue
        try:
            content = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Ignoring unreadable .env file %s: %s", target, exc)
            continue

        if first_loaded is None:
            first_loaded = target

        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            if key not in DOTENV_ALLOWED_KEYS:
                continue
            val = val.strip().strip('"').strip("'").strip()
            if not val:
                continue
            if not os.environ.get(key, "").strip():
                os.environ[key] = val

    return first_loaded


def _check_float(
    name: str,
    value: Any,
    *,
    minimum: float,
    maximum: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if exclusive_min:
        if fval <= minimum:
            raise ConfigError(f"{name} must be > {minimum}, got {fval!r}")
    elif fval < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {fval!r}")
    if maximum is not None and fval > maximum:
        raise ConfigError(f"{name} must be <= {maximum}, got {fval!r}")
    return fval


def _check_int(
    name: str,
    value: Any,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be an integer in {minimum}..{maximum}, got {value!r}")
    return value


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be a boolean, got {value!r}")
    return value


def _check_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be a string, got {value!r}")
    return value


@dataclass
class AppConfig:
    """Typed application settings shared across CLI, core engine, and Milestone 3 UI."""

    mode: GuardMode = GuardMode.INTRUDER_GUARD
    tolerance: float = 0.55
    interval: float = 0.2
    streak_limit: int = 2
    shoulder_surf_streak: int = 1
    owner_grace: float = 5.0
    walk_away_seconds: float = 30.0
    lock_cooldown: float = 15.0
    camera_error_threshold: int = 10
    max_snapshots: int = 50
    camera_index: int = 0
    show_preview: bool = True
    language: str = "auto"
    telegram_token: str = ""
    telegram_chat_id: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.mode, str) and not isinstance(self.mode, GuardMode):
            try:
                self.mode = GuardMode(self.mode)
            except ValueError as exc:
                raise ConfigError(f"Unsupported guard mode: {self.mode!r}") from exc
        if not isinstance(self.mode, GuardMode):
            raise ConfigError(f"mode must be a GuardMode, got {self.mode!r}")

        self.tolerance = _check_float(
            "tolerance", self.tolerance, minimum=0.0, maximum=2.0, exclusive_min=True
        )
        self.interval = _check_float("interval", self.interval, minimum=0.0)
        self.streak_limit = _check_int("streak_limit", self.streak_limit, minimum=1)
        self.shoulder_surf_streak = _check_int(
            "shoulder_surf_streak", self.shoulder_surf_streak, minimum=1
        )
        self.owner_grace = _check_float("owner_grace", self.owner_grace, minimum=0.0)
        self.walk_away_seconds = _check_float(
            "walk_away_seconds", self.walk_away_seconds, minimum=0.0, exclusive_min=True
        )
        self.lock_cooldown = _check_float("lock_cooldown", self.lock_cooldown, minimum=0.0)
        self.camera_error_threshold = _check_int(
            "camera_error_threshold", self.camera_error_threshold, minimum=1
        )
        self.max_snapshots = _check_int("max_snapshots", self.max_snapshots, minimum=1)
        self.camera_index = _check_int("camera_index", self.camera_index, minimum=0, maximum=15)
        self.show_preview = _check_bool("show_preview", self.show_preview)
        self.language = _check_str("language", self.language).strip().lower()
        if self.language not in ("auto", *SUPPORTED_LANGUAGES):
            raise ConfigError(
                f"Unsupported language {self.language!r}; expected 'auto' or one of "
                f"{SUPPORTED_LANGUAGES}."
            )
        self.telegram_token = _check_str("telegram_token", self.telegram_token).strip()
        self.telegram_chat_id = _check_str("telegram_chat_id", self.telegram_chat_id).strip()

    def to_state_machine_config(self) -> StateMachineConfig:
        """Convert relevant fields into an immutable ``StateMachineConfig``."""
        return StateMachineConfig(
            mode=self.mode,
            streak_limit=self.streak_limit,
            shoulder_surf_streak=self.shoulder_surf_streak,
            owner_grace=self.owner_grace,
            walk_away_seconds=self.walk_away_seconds,
            lock_cooldown=self.lock_cooldown,
            camera_error_threshold=self.camera_error_threshold,
        )

    def to_dict(self, *, redact_secrets: bool = False) -> dict[str, Any]:
        """Serialize configuration into a JSON-compatible dictionary."""
        token_value = (
            "[REDACTED]" if (redact_secrets and self.telegram_token) else self.telegram_token
        )
        return {
            "mode": self.mode.value,
            "tolerance": self.tolerance,
            "interval": self.interval,
            "streak_limit": self.streak_limit,
            "shoulder_surf_streak": self.shoulder_surf_streak,
            "owner_grace": self.owner_grace,
            "walk_away_seconds": self.walk_away_seconds,
            "lock_cooldown": self.lock_cooldown,
            "camera_error_threshold": self.camera_error_threshold,
            "max_snapshots": self.max_snapshots,
            "camera_index": self.camera_index,
            "show_preview": self.show_preview,
            "language": self.language,
            "telegram_token": token_value,
            "telegram_chat_id": self.telegram_chat_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AppConfig:
        """Construct a validated ``AppConfig`` from a mapping (unknown keys ignored)."""
        if not isinstance(data, Mapping):
            raise ConfigError("Configuration payload must be a JSON object.")
        defaults = cls()
        kwargs: dict[str, Any] = defaults.to_dict()
        for key in list(kwargs.keys()):
            if key in data:
                kwargs[key] = data[key]
        return cls(**kwargs)


@dataclass(frozen=True)
class LoadedConfig:
    """Resolved runtime config alongside persisted JSON Telegram values and env flags."""

    config: AppConfig
    persisted_telegram_token: str
    persisted_telegram_chat_id: str
    tg_token_from_env: bool
    tg_chat_id_from_env: bool


def load_config_with_sources(
    path: Path = DEFAULT_CONFIG_PATH,
    *,
    env: Mapping[str, str] | None = None,
) -> LoadedConfig:
    """Load ``AppConfig`` from ``path`` and apply env-var overrides while tracking sources.

    Non-empty ``FACEGUARD_TG_TOKEN`` and ``FACEGUARD_TG_CHAT_ID`` environment
    variables override the corresponding runtime fields without mutating the
    tracked persisted JSON values.
    """
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Failed to read config file {path}: {exc}") from exc
        config = AppConfig.from_dict(raw)
    else:
        config = AppConfig()

    persisted_token = config.telegram_token
    persisted_chat_id = config.telegram_chat_id

    environ = os.environ if env is None else env
    env_token = environ.get(ENV_TG_TOKEN, "").strip()
    env_chat_id = environ.get(ENV_TG_CHAT_ID, "").strip()
    tg_token_from_env = bool(env_token)
    tg_chat_id_from_env = bool(env_chat_id)
    if env_token:
        config.telegram_token = env_token
    if env_chat_id:
        config.telegram_chat_id = env_chat_id

    config.validate()
    return LoadedConfig(
        config=config,
        persisted_telegram_token=persisted_token,
        persisted_telegram_chat_id=persisted_chat_id,
        tg_token_from_env=tg_token_from_env,
        tg_chat_id_from_env=tg_chat_id_from_env,
    )


def load_config(
    path: Path = DEFAULT_CONFIG_PATH,
    *,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load ``AppConfig`` from ``path`` (if present) and apply env-var overrides.

    Non-empty ``FACEGUARD_TG_TOKEN`` and ``FACEGUARD_TG_CHAT_ID`` environment
    variables override the corresponding JSON fields.
    """
    return load_config_with_sources(path, env=env).config


def save_config(config: AppConfig, path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Validate and atomically persist ``config`` as JSON with ``0o600`` POSIX permissions."""
    config.validate()
    payload = (json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(path, payload)
    return path
