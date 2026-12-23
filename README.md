<div align="center">

# FaceLock

**Automatic screen-locking powered by 100% local facial recognition — zero cloud, zero telemetry, zero accounts.**

[![Latest Release](https://img.shields.io/github/v/release/tehmannx/face-lock)](https://github.com/tehmannx/face-lock/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/tehmannx/face-lock/ci.yml?branch=main&label=CI)](https://github.com/tehmannx/face-lock/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.12-blue.svg)](pyproject.toml)

[Overview](#overview) · [Download](#download) · [Protection Modes](#protection-modes) · [Features](#features) · [Privacy & Security](#privacy--security) · [Telegram Alerts](#optional-telegram-alerts) · [Developers & CLI](#developers--cli)

</div>

---

## Overview

Step away from your laptop for a coffee or work in a shared space, and it takes seconds for someone to glance over your shoulder or reach for your unlocked keyboard. FaceLock watches quietly through your webcam and locks your computer the instant an unrecognized face appears — or when you walk away. Complete a 30-second guided 3-angle face scan, pick a protection mode, and let FaceLock run in your system tray with a clean offline local dashboard.

## Download

Grab the standalone build for your OS from the [Latest Release](https://github.com/tehmannx/face-lock/releases/latest) — no Python installation required:

| Platform | Download Archive | Launch |
|---|---|---|
| **Windows (`x86_64`)** | [`face-lock-1.0.0-windows-x86_64.zip`](https://github.com/tehmannx/face-lock/releases/latest) | Extract and double-click `FaceLock.exe` |
| **Linux (`x86_64`)** | [`face-lock-1.0.0-linux-x86_64.tar.gz`](https://github.com/tehmannx/face-lock/releases/latest) | Extract and run `./FaceLock` |
| **macOS (`arm64`)** | [`face-lock-1.0.0-macos-arm64.tar.gz`](https://github.com/tehmannx/face-lock/releases/latest) | Extract and run `./FaceLock` |

<details>
<summary>Verify SHA-256 checksums</summary>

Download [`SHA256SUMS.txt`](https://github.com/tehmannx/face-lock/releases/latest/download/SHA256SUMS.txt) alongside your archive and verify the digest before running:

```powershell
# Windows (PowerShell)
Get-FileHash .\face-lock-1.0.0-windows-x86_64.zip -Algorithm SHA256
Get-Content .\SHA256SUMS.txt
```

```bash
# Linux
grep "face-lock-1.0.0-linux-x86_64.tar.gz" SHA256SUMS.txt | sha256sum -c -

# macOS
grep "face-lock-1.0.0-macos-arm64.tar.gz" SHA256SUMS.txt | shasum -a 256 -c -
```

</details>

<details>
<summary>First-launch note for unsigned binaries</summary>

Standalone releases are currently unsigned, so your OS may show a one-time security prompt on first launch:

- **Windows SmartScreen:** Click **More info → Run anyway**.
- **macOS Gatekeeper:** Right-click `FaceLock` → **Open**, or run `xattr -dr com.apple.quarantine ./FaceLock` in the extracted folder.
- **Camera permission:** Grant webcam access when prompted (Windows *Settings → Privacy & security → Camera*; macOS *System Settings → Privacy & Security → Camera*).

You can always verify `SHA256SUMS.txt` above or build directly from source under [Developers & CLI](#developers--cli).

</details>

## Protection Modes

Switch modes live anytime from the dashboard or system tray:

| Mode | When it locks | Best for |
|---|---|---|
| **Intruder Guard** *(Default)* | An unrecognized face appears while you are away (respects a short owner grace window so brief glances don't misfire) | Everyday desk protection when you step away |
| **Shoulder-Surf Shield** | Any unrecognized face enters the frame — even while you are sitting at the screen | Cafes, flights, offices, and sensitive work |
| **Walk-Away Auto-Lock** | You are continuously absent past your timeout (default `30s`), or immediately if an intruder appears while you're gone | Hands-free automatic locking whenever you leave |

Every intruder trigger is re-verified at full resolution before locking, your screen is locked immediately before any optional alert is sent, and your webcam is cleanly released until you unlock.

## Features

- **Guided 3-Angle Enrollment:** Hands-free 68-point landmark scan (Center, Slight Left, Slight Right) with strict single-face validation so bystanders are never enrolled.
- **Live Multi-Camera Switching:** Switch between built-in and USB webcams without restarting, displaying real hardware device names on Windows and Linux.
- **Local Intruder Snapshot Gallery:** Browse captured intruder JPEGs inside the dashboard with a click-to-enlarge lightbox, keyboard navigation, and single or bulk deletion.
- **6 Built-In Languages:** English, Español, Deutsch, Français, Português, and Italiano across the dashboard, tray menu, and Telegram alerts, with automatic OS language detection.
- **System Tray Control:** Start or stop protection, switch modes, and open the dashboard from the OS tray (`pystray`), with automatic headless fallback.
- **100% Offline Local Dashboard:** Dark-mode web UI served strictly on `127.0.0.1` with zero external scripts, fonts, or CDNs.

## Privacy & Security

- **100% On-Device Recognition:** All face detection and matching run locally on your machine — nothing leaves your device unless you opt in to Telegram photo alerts.
- **Zero Telemetry, Cloud, or CDNs:** No accounts, no tracking, no background phone-home calls, and no remote web assets.
- **Owner-Only Local Storage:** Face profiles (`encodings.npz`) and intruder snapshots live inside `~/.face_lock/` with strict `0o600` file permissions.
- **Automatic Secret Redaction:** Optional Telegram bot tokens are masked in the UI and automatically scrubbed from logs and error messages.

<details>
<summary>Technical security architecture</summary>

- **Loopback-Only Web Server:** Strictly binds to `127.0.0.1` (never `0.0.0.0`), with reverse-DNS bypass on `server_bind()`.
- **Host & HTTP Framing Guards:** Rejects any `Host` header other than `127.0.0.1:<port>` or `localhost:<port>` (`403`), enforces `Connection: close` with graceful half-close + bounded drain on `>= 400` responses, rejects duplicate/malformed `Content-Length` and `Transfer-Encoding` headers per RFC 9112 §6.3, and enforces security headers + `Host` validation on unsupported HTTP methods (`405`/`403`).
- **Session, CSRF & Cross-Site Protection:** Issues an `HttpOnly; SameSite=Strict` cookie (`facelock_session`) and a per-launch 256-bit CSRF token (`X-FaceLock-Token`, constant-time `hmac.compare_digest`), validates same-origin `Origin`/`Referer` on mutations, blocks cross-site/same-site/foreign-origin `GET /api/*` requests (`Sec-Fetch-Site`/`Origin`), and enforces `application/json` + a 64 KiB JSON body cap.
- **Strict Offline CSP:** Sends `Content-Security-Policy: default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'` (zero `'unsafe-inline'`), alongside `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cross-Origin-Resource-Policy: same-origin`.
- **Safe Biometric & Snapshot Storage:** Stores 128-d float vectors in NumPy `.npz` loaded strictly with `allow_pickle=False` (`0o600` inside `0o700` `~/.face_lock/`); legacy `.pkl` files are never auto-loaded. Intruder JPEGs are FIFO-bounded (default max 50) with `0o600` permissions.
- **Hardened Telegram Client:** Uses a dedicated no-redirect HTTP opener (captive portals/proxies fail closed), caps API responses at 64 KiB, redacts raw/URL-encoded/URL-embedded tokens, dispatches alerts asynchronously on a bounded worker pool after locking, and allowlists `.env` loading strictly to `FACEGUARD_TG_TOKEN` and `FACEGUARD_TG_CHAT_ID`.
- **Native OS Lock & Unlock Detection:** Uses native `user32.LockWorkStation` / `OpenInputDesktop` on Windows, `loginctl` / `xdg-screensaver` / `gnome-screensaver-command` / D-Bus (with bounded cumulative probe timeouts) on Linux, and `CGSession` / AppleScript / `pmset` + isolated camera unlock probe on macOS.

</details>

## Optional Telegram Alerts

Want a snapshot sent to your phone right after FaceLock locks your screen? Set it up in under a minute (or skip it to stay 100% offline):

1. Open [@BotFather](https://t.me/BotFather) in Telegram, run `/newbot`, and copy your Bot Token.
2. In FaceLock's **Settings** (or Onboarding Step 2), paste your token, click **Auto-Detect Chat ID**, tap **Start** in your bot, and verify with **Send Test Alert**.
3. *(Optional)* To manage credentials via environment files instead of `config.json`, copy [`.env.example`](.env.example) to `.env` (in the app directory or `~/.face_lock/.env`) and set `FACEGUARD_TG_TOKEN` and `FACEGUARD_TG_CHAT_ID` — env overrides take precedence without ever writing secrets back into `config.json`.

## Developers & CLI

<details>
<summary>Install & Run from Source</summary>

Requires **Python 3.10–3.12** (`>=3.10,<3.13`, matching pre-compiled `dlib-bin` wheels so zero C++ or CMake compilation is needed) and a webcam.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1

# 1. Install binary-safe dependencies (dlib-bin, face-recognition-models, setuptools<81, opencv-python, numpy, Pillow, pystray)
pip install -e .

# 2. Install face_recognition without transitive deps so pip does not compile source-only dlib
pip install --no-deps face_recognition
```

Launch the local dashboard + system tray or CLI:

```bash
# Local 127.0.0.1 dashboard + system tray
face-lock-ui                # or: face-lock --ui

# CLI enrollment & monitoring
face-lock --enroll          # or: python3 faceguard.py --enroll
face-lock                   # or: python3 faceguard.py
```

</details>

<details>
<summary>CLI Reference</summary>

All flags apply to `face-lock`, `python3 faceguard.py`, and the standalone `FaceLock` binary (`face-lock-ui` accepts `--version`, `--port`, `--no-browser`, `--no-tray`, `--camera`, `--config`, `--encodings`, and `--snapshots-dir`):

| Flag | Default | Description |
|---|---|---|
| `--version` | — | Print the FaceLock version and exit |
| `--ui` | off *(default on standalone binary)* | Launch the local `127.0.0.1` web dashboard and system tray |
| `--monitor` | default on `face-lock` | Run CLI monitoring mode explicitly (overrides UI default on standalone binary) |
| `--port INT` | `8765` | Preferred localhost port for `--ui` / `face-lock-ui` (auto-falls back if busy) |
| `--no-browser` | off | Do not automatically open the dashboard in a browser |
| `--no-tray` | off | Run `--ui` / `face-lock-ui` without the system tray icon (headless mode) |
| `--mode MODE` | `intruder_guard` | Protection mode: `intruder_guard`, `shoulder_surf`, or `walk_away` |
| `--walk-away-seconds FLOAT` | `30.0` | Seconds of owner absence before auto-lock in `walk_away` mode |
| `--enroll` | — | Enroll or re-enroll your face via CLI (**Space** to capture, **Q** to save) |
| `--reset` | — | Delete saved face encodings (`~/.face_lock/encodings.npz`) and exit |
| `--tolerance FLOAT` | `0.55` | Face match strictness — lower is stricter (`0.0 < tolerance <= 2.0`) |
| `--interval FLOAT` | `0.2` | Seconds between idle recognition checks |
| `--streak INT` | `2` (`1` in `shoulder_surf`) | Consecutive unknown-face frames required to trigger a lock |
| `--owner-grace FLOAT` | `5.0` | Seconds after last owner sighting during which intruder locks are suppressed |
| `--camera INT` | `0` | Camera device index (`0..15`) |
| `--no-preview` | off | Run CLI monitoring silently without the OpenCV preview window |
| `--test-telegram` | — | Send a test Telegram alert and exit |
| `--config PATH` | `~/.face_lock/config.json` | Path to JSON configuration file |
| `--encodings PATH` | `~/.face_lock/encodings.npz` | Path to `.npz` face encodings file |
| `--snapshots-dir PATH` | `~/.face_lock/snapshots` | Directory for intruder snapshots |

</details>

<details>
<summary>Local Data & Configuration Paths</summary>

| Path | Purpose |
|---|---|
| `~/.face_lock/config.json` | Persisted application settings (`0o600` POSIX perms; `FACEGUARD_TG_*` env vars override Telegram fields) |
| `~/.face_lock/encodings.npz` | Enrolled 128-d face encodings (NumPy `.npz`, `allow_pickle=False`, `0o600` POSIX perms; removed by `--reset`) |
| `~/.face_lock/snapshots/` | FIFO-bounded intruder JPEGs (`intruder_YYYYMMDD_HHMMSS_ffffff.jpg`, `0o600` POSIX perms, default max 50) |
| `.env` / `~/.face_lock/.env` | Optional Telegram credentials (`FACEGUARD_TG_TOKEN`, `FACEGUARD_TG_CHAT_ID`; app/repo `.env` checked first) |

</details>

<details>
<summary>Building Standalone Binaries Locally</summary>

```bash
pip install -e ".[build]"
python packaging/build.py
python packaging/smoke_test.py --bundle-dir dist/FaceLock
```

`packaging/build.py` creates a reproducible PyInstaller `--onedir` bundle in `dist/FaceLock` and archives it as `dist/face-lock-<version>-<os>-<arch>.{zip,tar.gz}`. Run `python packaging/build.py --dry-run` to validate inputs without compiling.

</details>

## License

MIT License — see [LICENSE](LICENSE).
