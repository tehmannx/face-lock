# FaceLock (formerly FaceGuard)

Local, free, privacy-first webcam screen locker (local `127.0.0.1` web dashboard, system tray, and CLI) for Windows, Linux, and macOS. Locks your screen when an unrecognized face appears (or when you walk away) — face detection and recognition run 100% locally with no cloud or subscription.

## Requirements

- Windows, Linux, or macOS
- Python 3.10–3.12 (`>=3.10,<3.13`, matching pre-compiled `dlib-bin` wheel coverage)
- A webcam (built-in or USB)

## Quick Start

Install from source using pre-compiled `dlib-bin` wheels (zero C++ / CMake compilation required on Windows, Linux, and macOS):

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1

# 1. Install binary-safe dependencies (dlib-bin, face-recognition-models, setuptools<81, opencv-python, numpy, Pillow, pystray)
pip install -e .

# 2. Install face_recognition without transitive deps so pip does not compile source-only dlib
pip install --no-deps face_recognition

# 3. Launch the local 127.0.0.1 dark-mode dashboard + system tray (guided 3-angle enrollment, mode picker, Telegram test)
face-lock-ui                # or: face-lock --ui

# Or use the CLI directly:
face-lock --enroll          # or: python3 faceguard.py --enroll
face-lock                   # or: python3 faceguard.py
```

In the local web dashboard (`http://127.0.0.1:8765`, bound strictly to loopback), use **Enroll Face** for guided 3-angle capture (front, left, right), switch modes or sensitivity live, configure Telegram alerts with one-click test delivery, and control protection from the system tray icon.

During CLI enrollment, make sure **only your face** is in frame (frames with 0 or >1 faces are rejected so bystanders cannot be enrolled), look at the camera, and press **Space** to capture from several angles (6–10 shots recommended). Press **Q** when done.

While monitoring, press **Q** in the preview window or **Ctrl+C** in the terminal to stop.

## Options

| Flag | Default | Description |
|---|---|---|
| `--ui` | off | Launch the local `127.0.0.1` dark-mode web dashboard and system tray (equivalent to `face-lock-ui`) |
| `--port INT` | `8765` | Preferred localhost port for `--ui` / `face-lock-ui` (falls back to an ephemeral port if busy) |
| `--no-browser` | off | Do not automatically open the dashboard in a browser when launching `--ui` / `face-lock-ui` |
| `--no-tray` | off | Run `--ui` / `face-lock-ui` without the system tray icon (headless / terminal mode) |
| `--mode MODE` | `intruder_guard` | Protection mode: `intruder_guard`, `shoulder_surf`, or `walk_away` |
| `--walk-away-seconds FLOAT` | `30.0` | Seconds of owner absence before auto-lock in `walk_away` mode |
| `--enroll` | — | Enroll or re-enroll your face (strict single-face validation; saves `.npz`) |
| `--reset` | — | Delete saved face data (`~/.face_lock/encodings.npz`) and exit |
| `--tolerance FLOAT` | `0.55` | Match strictness — lower is stricter |
| `--interval FLOAT` | `0.2` | Seconds between recognition checks while idle (skipped while a streak is building) |
| `--streak INT` | `2` (`1` in `shoulder_surf`) | Consecutive unknown-face frames before locking |
| `--owner-grace FLOAT` | `5.0` | Seconds after last owner sighting during which intruder locking is suppressed |
| `--no-preview` | off | Run silently without the camera preview window |
| `--test-telegram` | — | Send a test Telegram message to verify credentials and exit |

## Telegram Alerts

Optionally receive a photo of the intruder on your phone each time the screen locks (leave the variables blank or unset to disable).

1. Message [@BotFather](https://t.me/BotFather) on Telegram → `/newbot` → follow the prompts → copy the bot token.
2. Send any message to your new bot to open a chat with it.
3. Get your chat ID — open this URL in a browser (replace `<TOKEN>` with yours):
   ```
   https://api.telegram.org/bot<TOKEN>/getUpdates
   ```
   Look for `"chat":{"id": <YOUR_CHAT_ID>}`.
4. Copy `.env.example` to `.env` and edit it:
   ```
   FACEGUARD_TG_TOKEN="123456789:ABCdef..."
   FACEGUARD_TG_CHAT_ID="123456789"
   ```

`.env` is loaded automatically on startup from the project directory first, then `~/.face_lock/.env` (without overriding existing environment variables). For security, only `FACEGUARD_TG_TOKEN` and `FACEGUARD_TG_CHAT_ID` are read from `.env`. It is listed in `.gitignore` and will never be committed. Alerts are sent **after** the screen locks so network latency never delays locking.

## How It Works

1. A background thread continuously drains the camera so each check evaluates the freshest frame, sleeping `--interval` seconds (`0.2`s default) when idle and running without delay while an unknown-face streak is building.
2. Each frame is downscaled (`0.5×`) for local HOG face detection, and detected faces are compared against your enrolled `.npz` encodings using `--tolerance` (`0.55` default).
3. **Three protection modes:**
   - **`intruder_guard` (default):** Locks after `--streak` consecutive unknown-face frames while you are absent and outside `--owner-grace` (`5.0`s). No-face frames reset the streak and do not lock.
   - **`shoulder_surf`:** Locks immediately on any unrecognized face even while you are present (bypassing `--owner-grace`).
   - **`walk_away`:** Locks after you have been continuously absent for `--walk-away-seconds` (`30.0`s default) without saving a snapshot or sending an alert; if an unknown face appears while you are absent, triggers an intruder lock with snapshot and alert.
4. For intruder and shoulder-surf triggers, FaceLock re-checks the candidate frame at **full resolution** to avoid false locks from partial detections, saves a raw `0o600` JPEG snapshot to `~/.face_lock/snapshots/` (FIFO-bounded to 50 snapshots), **locks the screen first**, and sends the optional Telegram alert afterward (with bot tokens redacted from all errors/logs).
5. After locking, the camera is cleanly paused while waiting for screen unlock and reopened automatically on resume in the same process (no `os.execv` self-replacement).

## File Locations

| Path | Contents |
|---|---|
| `~/.face_lock/encodings.npz` | Your enrolled face encodings (NumPy `.npz`, `allow_pickle=False`, `0o600` POSIX perms; deleted by `--reset`) |
| `~/.face_lock/config.json` | Persisted application settings (`0o600` POSIX perms; `FACEGUARD_TG_*` env vars override JSON Telegram fields) |
| `~/.face_lock/snapshots/` | Bounded intruder JPEGs (`intruder_YYYYMMDD_HHMMSS_ffffff.jpg`, `0o600` POSIX perms, max 50 FIFO) |
| `.env` / `~/.face_lock/.env` | Optional Telegram credentials (allowlisted to `FACEGUARD_TG_TOKEN` & `FACEGUARD_TG_CHAT_ID`; repo `.env` checked first, then `~/.face_lock/.env`) |

> **Migrating from `v0.1`:** Legacy `~/.faceguard_encodings.pkl` files are never auto-loaded for security reasons. Run `face-lock --enroll` to generate `~/.face_lock/encodings.npz`.

## Troubleshooting

**"Cannot open camera"** — go to System Settings → Privacy & Security → Camera and grant access to Terminal (or your IDE).

**Too many false locks** — increase `--tolerance` (e.g. `0.6`), `--streak` (e.g. `5`), or `--owner-grace` (e.g. `8.0`). Re-enrolling in the same lighting conditions as your workspace also helps.

**Screen doesn't lock** — FaceLock uses native `LockWorkStation()` on Windows, tries `loginctl lock-session` → `xdg-screensaver lock` → `gnome-screensaver-command -l` on Linux, and tries `CGSession` → AppleScript `Cmd+Ctrl+Q` → `pmset sleepnow` on macOS. On macOS, the AppleScript method requires Accessibility permission (System Settings → Privacy & Security → Accessibility), and `pmset sleepnow` only locks if macOS is set to require a password after sleep or screen saver.

## License

MIT — see [LICENSE](LICENSE).
