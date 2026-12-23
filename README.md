# FaceLock

[![CI](https://github.com/tehmannx/face-lock/actions/workflows/ci.yml/badge.svg)](https://github.com/tehmannx/face-lock/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/tehmannx/face-lock)](https://github.com/tehmannx/face-lock/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.12-blue.svg)](pyproject.toml)

FaceLock is a free, open-source webcam screen locker for Windows, Linux, and macOS that locks your computer the moment an unrecognized face appears or when you walk away. It ships with a dark-mode local dashboard, system tray controls, optional Telegram photo alerts, and a full CLI — all running **100% locally** on your machine.

> **Privacy First:** Zero cloud processing, zero telemetry, zero subscriptions, and zero external web assets. Face detection and recognition run entirely on your device, and the local web dashboard binds strictly to `127.0.0.1`.

---

## Quick Start — Standalone Download (No Python Required)

Download the pre-built standalone archive for your platform from the [Latest Release](https://github.com/tehmannx/face-lock/releases/latest):

| Platform | Archive Pattern | Executable Inside Archive |
|---|---|---|
| **Windows (`x86_64`)** | `face-lock-<version>-windows-x86_64.zip` | `FaceLock.exe` |
| **Linux (`x86_64`)** | `face-lock-<version>-linux-x86_64.tar.gz` | `./FaceLock` |
| **macOS (`arm64`)** | `face-lock-<version>-macos-arm64.tar.gz` | `./FaceLock` |

### 1. Verify Checksum (Recommended)

Download [`SHA256SUMS.txt`](https://github.com/tehmannx/face-lock/releases/latest/download/SHA256SUMS.txt) alongside your archive and verify the SHA-256 digest:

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

### 2. Extract & Launch

Extract the archive and run **`FaceLock.exe`** (Windows) or **`./FaceLock`** (Linux / macOS):

- **Double-click or run with no arguments** to start the local `127.0.0.1` web dashboard and system tray icon, then complete the guided 3-angle face scan.
- **Pass CLI flags** (for example `./FaceLock --monitor --no-preview`, `./FaceLock --enroll`, or `./FaceLock --version`) to run directly in CLI mode.

> **Unsigned Binary Note:** Standalone builds are currently unsigned, so Windows SmartScreen (*More info → Run anyway*) or macOS Gatekeeper (right-click → *Open*, or `xattr -dr com.apple.quarantine ./face-lock-*`) may prompt on first launch. You can always verify `SHA256SUMS.txt` or build directly from source below.

---

## Install from Source (Developers)

Requires **Python 3.10–3.12** (`>=3.10,<3.13`, matching pre-compiled `dlib-bin` wheel coverage so zero C++ / CMake compilation is needed) and a built-in or USB webcam.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1

# 1. Install binary-safe dependencies (dlib-bin, face-recognition-models, setuptools<81, opencv-python, numpy, Pillow, pystray)
pip install -e .

# 2. Install face_recognition without transitive deps so pip does not compile source-only dlib
pip install --no-deps face_recognition
```

Launch FaceLock via any of the three entry points:

```bash
# Local 127.0.0.1 dark-mode dashboard + system tray
face-lock-ui                # or: face-lock --ui

# CLI enrollment & monitoring
face-lock --enroll          # or: python3 faceguard.py --enroll
face-lock                   # or: python3 faceguard.py
```

To build and smoke-test a standalone bundle locally:

```bash
pip install -e ".[build]"
python packaging/build.py
python packaging/smoke_test.py --bundle-dir dist/FaceLock
```

---

## Protection Modes

Switch modes live in the web dashboard or via `--mode`:

| Mode | CLI Value | When It Locks | Owner Present? | Snapshot & Alert | Key Defaults |
|---|---|---|---|---|---|
| **Intruder Guard** *(default)* | `intruder_guard` | Unrecognized face appears for consecutive frames while you are absent and outside the owner grace period | Suppressed while you are visible (and for `--owner-grace` after) | Yes (saved locally + optional Telegram photo) | `--streak 2`, `--owner-grace 5.0` |
| **Shoulder-Surf Shield** | `shoulder_surf` | Any unrecognized face appears behind or beside you, even while you are sitting at the screen | Locks immediately (bypasses owner grace) | Yes (saved locally + optional Telegram photo) | `--streak 1` |
| **Walk-Away Auto-Lock** | `walk_away` | You are continuously absent for `--walk-away-seconds` — or immediately if an intruder appears while you are away | Suppressed while you are visible | Walk-away: lock only (no snapshot/alert). Intruder while away: snapshot + alert | `--walk-away-seconds 30.0`, `--streak 2` |

For every intruder or shoulder-surf trigger, FaceLock re-checks the candidate frame at **full resolution** (with low-contrast CLAHE owner rescue encoded strictly from the original unenhanced frame), saves a raw `0o600` JPEG locally, **locks the screen first**, and sends any optional Telegram alert afterward on a bounded background thread so network latency never delays locking. After locking, the camera is cleanly released until your session unlocks.

---

## Features Overview

- **Guided 3-Angle 68-Point Enrollment:** Hands-free Apple Face ID-style onboarding tracks horizontal head yaw via 68-point facial landmarks (Center → Slight Left → Slight Right, 6 total encodings) with strict single-face validation so bystanders are never enrolled.
- **Live Multi-Camera Hot-Switching:** Switch between built-in and USB cameras live without restarting, showing real hardware device names on Windows (DirectShow via `cv2-enumerate-cameras`) and Linux (V4L2 sysfs).
- **Interactive Snapshots Gallery:** Inspect captured intruder JPEGs inside the local dashboard with a click-to-enlarge lightbox, keyboard navigation, per-card deletion, and bulk selection delete.
- **6-Language Interface:** Full localization across the web dashboard, system tray menu, and Telegram captions in **English (`en`)**, **Español (`es`)**, **Deutsch (`de`)**, **Français (`fr`)**, **Português (`pt`)**, and **Italiano (`it`)**, with automatic OS language detection.
- **Optional Telegram Photo Alerts:** One-click Chat ID auto-discovery (`@BotFather` bot link + `getUpdates`), live test alerts (including unsaved form values), automatic retry on transient timeouts, and `.env` / environment variable override support.
- **System Tray Controls:** Arm/disarm protection, open the dashboard, and quit cleanly from the OS tray (`pystray`), with automatic headless fallback when no desktop tray backend is available.

### OS Support Matrix

| OS | Standalone Archive | Screen Locking | Unlock Detection | Camera Hardware Names |
|---|---|---|---|---|
| **Windows 10/11 (`x86_64`)** | `.zip` | Native `user32.LockWorkStation()` | Native `OpenInputDesktop` | DirectShow (`cv2-enumerate-cameras`) |
| **Linux (`x86_64`)** | `.tar.gz` | `loginctl lock-session` → `xdg-screensaver lock` → `gnome-screensaver-command -l` | `loginctl` / `gnome-screensaver` / D-Bus | V4L2 (`/sys/class/video4linux`) |
| **macOS (`arm64`)** | `.tar.gz` | `CGSession -suspend` → AppleScript `Cmd+Ctrl+Q` → `pmset sleepnow` | Isolated subprocess camera probe | Generic index labels |

---

## Security & Privacy Architecture

FaceLock is designed to minimize attack surface on your local workstation:

- **Loopback-Only Web Server:** Strictly binds to `127.0.0.1` (never `0.0.0.0`).
- **DNS-Rebinding Protection:** Rejects any request whose `Host` header is not exactly `127.0.0.1:<port>` or `localhost:<port>` with `403`.
- **Authenticated Local API:** Issues an `HttpOnly; SameSite=Strict` session cookie (`facelock_session`) and a per-launch 256-bit CSRF token (`X-FaceLock-Token`, verified with `hmac.compare_digest`), enforces same-origin `Origin`/`Referer` validation on mutating requests, blocks cross-site/foreign-origin `GET /api/*` requests (`Sec-Fetch-Site` / `Origin`), enforces `application/json` + a 64 KiB body limit, and closes sockets on `>= 400` responses.
- **Strict Offline Content Security Policy:** Sends `Content-Security-Policy: default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'` alongside `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cross-Origin-Resource-Policy: same-origin` — zero `'unsafe-inline'`, zero CDNs, zero external scripts/fonts.
- **Safe Biometric Storage:** Stores 128-d float encodings in NumPy `.npz` format loaded strictly with `allow_pickle=False`, written atomically with `0o600` POSIX permissions inside a `0o700` `~/.face_lock/` directory. Legacy `.pkl` files are never auto-loaded.
- **Secret Hygiene & Bounded Retention:** Redacts Telegram bot tokens (raw, URL-encoded, and URL-embedded) from all logs and error strings, caps Telegram API responses at 64 KiB, allowlists `.env` imports strictly to `FACEGUARD_TG_TOKEN` and `FACEGUARD_TG_CHAT_ID`, and FIFO-bounds local `0o600` snapshots (default max 50).

---

## Telegram Alerts (Optional)

Receive a photo of the intruder on your phone whenever the screen locks (leave blank to keep FaceLock 100% offline):

- **Via the Web Dashboard (Recommended):** Create a bot with [@BotFather](https://t.me/BotFather) (`/newbot`), paste the bot token into **Settings** (or Onboarding Step 2), click **Auto-Detect Chat ID**, send any message to your bot, and click **Send Test Alert**.
- **Via `.env` or Environment Variables:** Copy [`.env.example`](.env.example) to `.env` (in the app/repo directory or `~/.face_lock/.env`) or export `FACEGUARD_TG_TOKEN` and `FACEGUARD_TG_CHAT_ID`:

```dotenv
FACEGUARD_TG_TOKEN="123456789:ABCdef..."
FACEGUARD_TG_CHAT_ID="123456789"
```

Environment variables override values in `config.json` without ever writing your env secrets into `config.json`. Only `FACEGUARD_TG_TOKEN` and `FACEGUARD_TG_CHAT_ID` are read from `.env`.

---

## CLI Reference

All flags below apply to `face-lock`, `python3 faceguard.py`, and the standalone `FaceLock` binary (`face-lock-ui` supports `--version`, `--port`, `--no-browser`, `--no-tray`, `--camera`, `--config`, `--encodings`, and `--snapshots-dir`):

| Flag | Default | Description |
|---|---|---|
| `--version` | — | Print the FaceLock version and exit |
| `--ui` | off *(default on standalone binary)* | Launch the local `127.0.0.1` dark-mode web dashboard and system tray (equivalent to `face-lock-ui`) |
| `--monitor` | default on `face-lock` | Run CLI monitoring mode explicitly (overrides the UI default on the standalone `FaceLock` binary) |
| `--port INT` | `8765` | Preferred localhost port for `--ui` / `face-lock-ui` (falls back to an ephemeral `127.0.0.1` port if busy) |
| `--no-browser` | off | Do not automatically open the dashboard in a browser when launching `--ui` / `face-lock-ui` |
| `--no-tray` | off | Run `--ui` / `face-lock-ui` without the system tray icon (headless / terminal mode) |
| `--mode MODE` | `intruder_guard` | Protection mode: `intruder_guard`, `shoulder_surf`, or `walk_away` |
| `--walk-away-seconds FLOAT` | `30.0` | Seconds of owner absence before auto-lock in `walk_away` mode |
| `--enroll` | — | Enroll or re-enroll your face via CLI (strict single-face validation; press **Space** to capture, **Q** to save) |
| `--reset` | — | Delete saved face encodings (`~/.face_lock/encodings.npz`) and exit |
| `--tolerance FLOAT` | `0.55` | Face match strictness — lower is stricter (`0.0 < tolerance <= 2.0`) |
| `--interval FLOAT` | `0.2` | Seconds between recognition checks while idle (skipped while an unknown-face streak is building) |
| `--streak INT` | `2` (`1` in `shoulder_surf`) | Consecutive unknown-face frames required to trigger a lock |
| `--owner-grace FLOAT` | `5.0` | Seconds after last owner sighting during which intruder locks are suppressed |
| `--camera INT` | `0` | Camera device index (`0..15`) |
| `--no-preview` | off | Run CLI monitoring silently without the OpenCV preview window |
| `--test-telegram` | — | Send a test Telegram message to verify credentials and exit |
| `--config PATH` | `~/.face_lock/config.json` | Path to JSON configuration file |
| `--encodings PATH` | `~/.face_lock/encodings.npz` | Path to `.npz` face encodings file |
| `--snapshots-dir PATH` | `~/.face_lock/snapshots` | Directory for intruder snapshots |

While CLI monitoring is active, press **Q** in the preview window or **Ctrl+C** in the terminal to stop.

---

## Local File Layout

| Path | Purpose |
|---|---|
| `~/.face_lock/config.json` | Persisted application settings (`0o600` POSIX perms; `FACEGUARD_TG_*` env vars override JSON Telegram fields) |
| `~/.face_lock/encodings.npz` | Enrolled 128-d face encodings (NumPy `.npz`, `allow_pickle=False`, `0o600` POSIX perms; removed by `--reset`) |
| `~/.face_lock/snapshots/` | FIFO-bounded intruder JPEGs (`intruder_YYYYMMDD_HHMMSS_ffffff.jpg`, `0o600` POSIX perms, default max 50) |
| `.env` / `~/.face_lock/.env` | Optional Telegram credentials (allowlisted to `FACEGUARD_TG_TOKEN` and `FACEGUARD_TG_CHAT_ID`; app/repo `.env` checked before `~/.face_lock/.env`) |

> **Migrating from `v0.1`:** Legacy `~/.faceguard_encodings.pkl` files are never auto-loaded for security reasons. Re-enroll via the dashboard or `face-lock --enroll` to generate `~/.face_lock/encodings.npz`.

---

## Troubleshooting

- **"Cannot open camera":** Grant camera access to FaceLock / Terminal (macOS: *System Settings → Privacy & Security → Camera*; Windows: *Settings → Privacy & security → Camera*). If you have multiple webcams, choose your device in **Settings** or pass `--camera <index>`.
- **Too many false locks:** Increase `--tolerance` (e.g., `0.60`), `--streak` (e.g., `3`–`5`), or `--owner-grace` (e.g., `8.0`), or re-enroll in the same lighting conditions as your workspace.
- **Screen doesn't lock:** On macOS, the AppleScript fallback (`Cmd+Ctrl+Q`) requires Accessibility permission (*System Settings → Privacy & Security → Accessibility*), and `pmset sleepnow` only locks if macOS is configured to require a password after sleep or screen saver. On Linux, ensure `loginctl`, `xdg-screensaver`, or `gnome-screensaver-command` is installed and active in your session.

---

## License

MIT — see [LICENSE](LICENSE).
