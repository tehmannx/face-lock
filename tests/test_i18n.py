"""Tests for multi-language i18n engine, locale parity, and HTML key integrity."""

from __future__ import annotations

import importlib.resources
import json
import re

import pytest

from face_lock.config import AppConfig, ConfigError
from face_lock.i18n import (
    LANGUAGE_LABELS,
    SUPPORTED_LANGUAGES,
    detect_system_language,
    load_translations,
    normalize_language,
    translate,
)

PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")
HTML_I18N_ATTR_RE = re.compile(r'data-i18n(?:-placeholder)?="([^"]+)"')


def _read_raw_locale(lang: str) -> dict[str, str]:
    raw = (
        importlib.resources.files("face_lock")
        .joinpath("locales", f"{lang}.json")
        .read_bytes()
    )
    data = json.loads(raw.decode("utf-8"))
    assert isinstance(data, dict)
    return data


def test_all_six_locales_have_exact_key_and_placeholder_parity_with_en() -> None:
    assert SUPPORTED_LANGUAGES == ("en", "es", "de", "fr", "pt", "it")
    assert set(LANGUAGE_LABELS.keys()) == set(SUPPORTED_LANGUAGES)

    en_catalog = _read_raw_locale("en")
    assert len(en_catalog) > 80
    en_keys = set(en_catalog.keys())

    for lang in SUPPORTED_LANGUAGES:
        catalog = _read_raw_locale(lang)
        assert set(catalog.keys()) == en_keys, (
            f"Locale {lang}.json key mismatch: "
            f"missing={en_keys - set(catalog.keys())}, "
            f"extra={set(catalog.keys()) - en_keys}"
        )
        for key, value in catalog.items():
            assert isinstance(value, str) and value.strip(), (
                f"Empty or non-string translation in {lang}.json for key {key!r}"
            )
            en_placeholders = set(PLACEHOLDER_RE.findall(en_catalog[key]))
            lang_placeholders = set(PLACEHOLDER_RE.findall(value))
            assert lang_placeholders == en_placeholders, (
                f"Placeholder mismatch in {lang}.json[{key!r}]: "
                f"expected {en_placeholders}, got {lang_placeholders}"
            )


def test_every_html_data_i18n_key_exists_in_en_locale() -> None:
    en_catalog = load_translations("en")
    html = (
        importlib.resources.files("face_lock.web")
        .joinpath("static", "index.html")
        .read_text(encoding="utf-8")
    )
    keys = set(HTML_I18N_ATTR_RE.findall(html))
    assert len(keys) >= 40
    missing = keys - set(en_catalog.keys())
    assert not missing, f"index.html references missing i18n keys: {sorted(missing)}"


@pytest.mark.parametrize(
    ("raw_code", "expected"),
    [
        ("en", "en"),
        ("EN-US", "en"),
        ("es-ES", "es"),
        ("es_MX", "es"),
        ("de-AT", "de"),
        ("de_DE.UTF-8", "de"),
        ("fr-CA", "fr"),
        ("pt-BR", "pt"),
        ("it-IT", "it"),
        ("auto", "en"),
        ("ja-JP", "en"),
        ("C", "en"),
        ("", "en"),
        (None, "en"),
    ],
)
def test_normalize_language_handles_variants_and_unknown_codes(
    raw_code: str | None, expected: str
) -> None:
    assert normalize_language(raw_code) == expected


def test_translate_substitutes_safely_and_never_crashes_on_missing_keys_or_params() -> None:
    assert translate("action.start_protection", lang="en") == "Start Protection"
    assert translate("action.stop_protection", lang="de") == "Schutz stoppen"
    assert translate("tray.status", lang="fr", status="ACTIF") == "FaceLock — ACTIF"
    # Missing placeholder keeps literal token instead of raising KeyError.
    assert translate("tray.status", lang="en") == "FaceLock — {status}"
    # Missing key returns key itself.
    assert translate("nonexistent.key", lang="es") == "nonexistent.key"


def test_config_default_owner_grace_and_language_validation() -> None:
    cfg = AppConfig()
    assert cfg.owner_grace == 5.0
    assert cfg.language == "auto"

    cfg_de = AppConfig(language="DE")
    assert cfg_de.language == "de"

    with pytest.raises(ConfigError, match="Unsupported language"):
        AppConfig(language="zz")


@pytest.mark.parametrize(
    ("raw_code", "expected"),
    [
        ("English_United States", "en"),
        ("Spanish_Spain", "es"),
        ("Spanish_Mexico.1252", "es"),
        ("German_Germany", "de"),
        ("French_France", "fr"),
        ("Portuguese_Brazil.1252", "pt"),
        ("Italian_Italy", "it"),
        ("spanish", "es"),
        ("GERMAN", "de"),
        ("es@valencia", "es"),
        ("de_DE@euro", "de"),
        ("fr_FR.UTF-8@euro", "fr"),
        ("it_IT@euro.UTF-8", "it"),
    ],
)
def test_normalize_language_supports_windows_crt_names_and_posix_modifiers(
    raw_code: str, expected: str
) -> None:
    """QA-004: Windows CRT locale names and POSIX @modifiers normalize cleanly."""
    assert normalize_language(raw_code) == expected


def test_detect_system_language_handles_windows_crt_and_posix_modifiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-004: detect_system_language() routes getlocale() and env vars through shared parser."""
    for env_key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(env_key, raising=False)

    # Windows CRT locale name from locale.getlocale()
    monkeypatch.setattr("face_lock.i18n.locale.getlocale", lambda: ("German_Germany", "1252"))
    assert detect_system_language() == "de"

    monkeypatch.setattr("face_lock.i18n.locale.getlocale", lambda: ("Spanish_Spain", "1252"))
    assert detect_system_language() == "es"

    # POSIX @modifier from locale.getlocale()
    monkeypatch.setattr("face_lock.i18n.locale.getlocale", lambda: ("es@valencia", "UTF-8"))
    assert detect_system_language() == "es"

    # When getlocale() is C/unsupported, falls back to env vars with Windows CRT or @modifier.
    monkeypatch.setattr("face_lock.i18n.locale.getlocale", lambda: ("C", None))
    monkeypatch.setenv("LANG", "fr_FR@euro")
    assert detect_system_language() == "fr"

    monkeypatch.setenv("LC_ALL", "Portuguese_Brazil.1252")
    assert detect_system_language() == "pt"
