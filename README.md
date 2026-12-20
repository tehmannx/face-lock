# FaceGuard

Local, free, camera-based screen locker CLI for macOS. Locks your screen when an unrecognized face appears — face detection and recognition run 100% locally with no cloud or subscription.

## Requirements

- macOS (CLI only; tested on Ventura+)
- Python 3.9+
- A webcam (built-in or USB)
- Homebrew & `cmake` (installed automatically by `install.sh` to compile `dlib`)

## Quick Start

```bash
# 1. Install dependencies (takes a few minutes — dlib compiles from source)
bash install.sh

# 2. Enroll your face
python3 faceguard.py --enroll

# 3. Start monitoring
python3 faceguard.py
```

If `python3` is Homebrew's Python, pip refuses to install system-wide (`externally-managed-environment`). Use a virtual environment instead, and activate it before running `faceguard.py`:

```bash
python3 -m venv .venv
source .venv/bin/activate
bash install.sh
```

During enrollment, make sure only your face is in frame, look at the camera, and press **Space** to capture from several angles (6–10 shots recommended). Press **Q** when done.

While monitoring, press **Q** in the preview window or **Ctrl+C** in the terminal to stop.

## Options

| Flag | Default | Description |
|---|---|---|
| `--enroll` | — | Enroll or re-enroll your face (overwrites saved encodings) |
| `--reset` | — | Delete saved face data (`~/.faceguard_encodings.pkl`) and exit |
| `--tolerance FLOAT` | `0.55` | Match strictness — lower is stricter |
| `--interval FLOAT` | `0.2` | Seconds between recognition checks while idle (skipped while a streak is building) |
| `--streak INT` | `2` | Consecutive unknown-face frames before locking |
| `--owner-grace FLOAT` | `5.0` | Seconds after last owner sighting during which locking is suppressed |
| `--no-preview` | off | Run silently without the camera preview window |

## Telegram Alerts

Optionally receive a photo of the intruder on your phone each time the screen locks (leave the variables blank or unset to disable).

1. Message [@BotFather](https://t.me/BotFather) on Telegram → `/newbot` → follow the prompts → copy the bot token.
2. Send any message to your new bot to open a chat with it.
3. Get your chat ID — open this URL in a browser (replace `<TOKEN>` with yours):
   ```
   https://api.telegram.org/bot<TOKEN>/getUpdates
   ```
   Look for `"chat":{"id": <YOUR_CHAT_ID>}`.
4. Edit `.env` (created from `.env.example` by `install.sh`, or copy `.env.example` to `.env`):
   ```
   FACEGUARD_TG_TOKEN="123456789:ABCdef..."
   FACEGUARD_TG_CHAT_ID="123456789"
   ```

`.env` is loaded automatically from the repository directory on startup (without overriding existing environment variables). It is listed in `.gitignore` and will never be committed. Alerts are sent **after** the screen locks so network latency never delays locking.

## How It Works

1. A background thread continuously drains the camera so each check evaluates the freshest frame, sleeping `--interval` seconds (`0.2`s default) when idle and running without delay while an unknown-face streak is building.
2. Each frame is downscaled (`0.5×`) for local HOG face detection, and detected faces are compared against your enrolled encodings using `--tolerance` (`0.55` default).
3. If an **unknown** face is seen while you are **not** present (and outside your `--owner-grace` window) for `--streak` consecutive frames (`2` default), FaceGuard re-checks the candidate frame at **full resolution** to avoid false locks from partial detections.
4. If the face is still unrecognized at full resolution, FaceGuard saves a raw JPEG snapshot to `~/.faceguard_snapshots/intruder_YYYYMMDD_HHMMSS.jpg`, **locks the screen**, and then sends the optional Telegram alert.
5. After locking, `needs_recovery` triggers `_wait_for_unlock()` (waiting until the screen is unlocked and the camera is readable again) followed by `os.execv(...)`, which restarts the process with the same options and fresh in-memory session state (so `LOCK_COOLDOWN` does not persist across post-lock restarts).
6. If you are present alongside a guest, locking is suppressed — even if detection momentarily misses your face, locking stays suppressed for `--owner-grace` seconds (`5.0`s default) after your last sighting.
7. **No-face frames do not lock:** If no face is visible (for example, walking away or covering the camera), the unknown-face streak resets to `0` and the screen is not locked.

## File Locations

| Path | Contents |
|---|---|
| `~/.faceguard_encodings.pkl` | Your enrolled face encodings (deleted by `--reset`) |
| `~/.faceguard_snapshots/` | Intruder JPEGs (`intruder_YYYYMMDD_HHMMSS.jpg`) |
| `.env` | Optional Telegram credentials in the repo directory (gitignored) |

## Troubleshooting

**"Cannot open camera"** — go to System Settings → Privacy & Security → Camera and grant access to Terminal (or your IDE).

**Too many false locks** — increase `--tolerance` (e.g. `0.6`), `--streak` (e.g. `5`), or `--owner-grace` (e.g. `8.0`). Re-enrolling in the same lighting conditions as your workspace also helps.

**Screen doesn't lock** — FaceGuard tries three macOS methods in order (`CGSession` → AppleScript `Cmd+Ctrl+Q` → `pmset sleepnow`). The AppleScript method requires Accessibility permission (System Settings → Privacy & Security → Accessibility), and `pmset sleepnow` only locks if macOS is set to require a password after sleep or screen saver.

## License

MIT — see [LICENSE](LICENSE).
