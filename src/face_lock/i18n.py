"""Lightweight, stdlib-only i18n engine shared across Web UI, Tray, and Telegram."""

from __future__ import annotations

import functools
import importlib.resources
import json
import locale
import os
import re
from pathlib import Path
from typing import Any

from face_lock.runtime import resolve_bundled_resource

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "es", "de", "fr", "pt", "it")

LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "es": "Español",
    "de": "Deutsch",
    "fr": "Français",
    "pt": "Português",
    "it": "Italiano",
}

_WINDOWS_CRT_LANGUAGE_MAP: dict[str, str] = {
    "english": "en",
    "spanish": "es",
    "german": "de",
    "french": "fr",
    "portuguese": "pt",
    "italian": "it",
}

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")


def _parse_supported_language(code: str | None) -> str | None:
    """Parse a BCP-47, POSIX, or Windows CRT locale name to a supported code, or ``None``."""
    if not isinstance(code, str):
        return None
    cleaned = code.strip().lower().replace("_", "-")
    if not cleaned or cleaned in ("auto", "c", "posix"):
        return None
    # Strip encoding/modifier suffixes such as "de-de.utf-8", "es@valencia", or "fr-fr@euro".
    cleaned = cleaned.split(".", 1)[0].split("@", 1)[0]
    primary = cleaned.split("-", 1)[0]
    if primary in SUPPORTED_LANGUAGES:
        return primary
    return _WINDOWS_CRT_LANGUAGE_MAP.get(primary)


def normalize_language(code: str | None) -> str:
    """Normalize a BCP-47, POSIX, or Windows CRT locale tag to a supported code."""
    return _parse_supported_language(code) or "en"


def detect_system_language() -> str:
    """Detect the OS language safely via ``locale.getlocale()``, falling back to ``'en'``."""
    try:
        loc_code, _ = locale.getlocale()
        parsed = _parse_supported_language(loc_code)
        if parsed is not None:
            return parsed
    except Exception:
        pass

    for env_key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        parsed = _parse_supported_language(os.environ.get(env_key))
        if parsed is not None:
            return parsed
    return "en"


def resolve_language(configured: str | None) -> str:
    """Resolve a configured language (``'auto'`` or explicit code) to a supported code."""
    if configured is None or (isinstance(configured, str) and configured.strip().lower() == "auto"):
        return detect_system_language()
    return normalize_language(configured)


def _read_locale_file(lang: str) -> dict[str, str]:
    filename = f"{lang}.json"
    bundled = resolve_bundled_resource("face_lock", "locales", filename)
    if bundled is not None and bundled.is_file():
        raw_bytes = bundled.read_bytes()
    else:
        try:
            raw_bytes = (
                importlib.resources.files("face_lock")
                .joinpath("locales", filename)
                .read_bytes()
            )
        except (FileNotFoundError, ModuleNotFoundError, NotADirectoryError, OSError):
            fallback_path = Path(__file__).resolve().parent / "locales" / filename
            raw_bytes = fallback_path.read_bytes()
    parsed = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in parsed.items()
        if isinstance(k, str) and isinstance(v, str)
    }


@functools.lru_cache(maxsize=16)
def _load_translations_cached(resolved_lang: str) -> dict[str, str]:
    base = _read_locale_file("en")
    if resolved_lang == "en":
        return base
    merged = dict(base)
    override = _read_locale_file(resolved_lang)
    for k, v in override.items():
        if v:
            merged[k] = v
    return merged


def load_translations(lang: str) -> dict[str, str]:
    """Return a copy of the translation catalog for ``lang``, merged over ``en.json``."""
    resolved = normalize_language(lang)
    return dict(_load_translations_cached(resolved))


def translate(key: str, lang: str = "en", **params: Any) -> str:
    """Translate ``key`` into ``lang`` with safe ``{name}`` substitution."""
    catalog = _load_translations_cached(normalize_language(lang))
    template = catalog.get(key, key)
    if not params:
        return template

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in params:
            return str(params[name])
        return match.group(0)

    return _PLACEHOLDER_RE.sub(_replace, template)
