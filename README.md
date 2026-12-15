# Tower

**RoyaleRL** — autonomous, self-learning Clash Royale agent (Reinforcement Learning + Computer Vision), built to run locally on a low-end Windows laptop (Intel i3 / 8 GB RAM). See `PRD.md` for the full requirements.

Pipeline: **phone screen (ADB screencap) → OpenCV vision state → MaskablePPO policy → ADB two-tap deploy**, with inter-match-only training updates.

> Target device is a **real Android phone over USB** (not an emulator) so the PC spends no CPU/RAM rendering the game. Legacy emulator-window capture (`capture.mode: window`) is still supported.

## Setup

### 1. Phone
- Settings → About phone → tap **Build number** 7× to unlock Developer options
- Developer options → **USB debugging** ON, **Stay awake** (while charging) ON
- Display → Screen timeout → Never; turn on Do Not Disturb
- Battery → Clash Royale → **Unrestricted**
- Connect by USB **data cable**, accept the "Allow USB debugging?" prompt (check *Always allow*)
- Set your in-game deck to the locked Phase-1 deck in `configs/default.yaml`
  (Giant, Knight, Musketeer, Mini P.E.K.K.A, Archers, Bomber, Arrows, Fireball)
- Use a burner account for training — botting violates Supercell's ToS

### 2. PC — ADB platform-tools
Download Android SDK Platform-Tools and extract to `C:\platform-tools`
(the code also auto-detects `adb` on PATH / WinGet / common emulator paths,
and `C:\platform-tools` is already in this machine's User PATH).

```powershell
adb version
adb devices        # expect: <serial>  device
adb shell wm size  # record the native resolution, e.g. Physical size: 1080x2400
```

### 3. PC — Python environment (3.10 or 3.11; project requires <3.12)
```powershell
cd "C:\Users\admin\Documents\Timepass\Royal Rl"
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests -q
```

### 4. Config (`configs/default.yaml`)
- `capture.mode: "adb"` — phone via screencap (default). `"window"` = old emulator capture.
- `adb.serial: ""` — auto-detects the first USB device from `adb devices`.
  Pin a device by setting its serial, or a WiFi target like `192.168.1.20:5555`.
- `emulator.target_width/height` is the **canonical vision size** (540×960):
  ADB frames are resized to it for processing, while taps are computed from
  the device's native resolution (queried automatically via `wm size`).
- ⚠️ `layout.*` coordinates are **unverified guesses**. They must be
  recalibrated on real phone frames (steps below) before live play.

## Calibration & data collection

```powershell
# 1) Dry-run: prints pixel targets for the phone resolution, sends no taps
python scripts/calibrate.py --dry-run

# 2) Live: start a Training Camp battle, then watch 4 card + 4 corner taps land
python scripts/calibrate.py --delay 1.0     # add --deploy-test inside a battle

# 3) Capture frames for template cropping (prints real screencap latency)
python scripts/collect_frames.py --count 50 --interval 1

# 4) Offline overlay check on a captured frame / live phone stream
python scripts/debug_overlay.py --synthetic
python scripts/debug_overlay.py --image data\frames\<frame>.png
python scripts/debug_overlay.py
```

From real frames, crop:
- `assets/templates/cards/<card>.png` — the 8 deck cards (hand + next slot)
- `assets/templates/screens/<state>.png` — MAIN_MENU / IN_BATTLE / MATCH_OVER anchors

Then tune `elixir_bar`, `tower_hp_bars`, `next_card_box`, `menu_taps` in
`configs/default.yaml` until the overlay reads correct elixir, tower HP, and screen state.

**Latency gate:** watch `Cap:` ms in the overlay / `collect_frames` output.
≤150 ms → keep `decision_hz: 10`; 150–250 ms → drop to 5; >250 ms → stop and
revisit a streaming (scrcpy) capture design.

## Run

```powershell
python scripts/run_random_agent.py --episodes 1    # full-match smoke test
python scripts/run_random_agent.py --episodes 10   # Milestone 3
python src/train.py --episodes 5                   # Milestone 4 smoke test
python src/train.py --episodes 200                 # self-learning loop
python src/train.py --eval-only --episodes 20      # inference only, no updates
```

Training checkpoints land in `checkpoints/`, replay rollouts in
`data/replay_buffer.h5`, metrics in `logs/metrics.csv` (all git-ignored).

## Every-session checklist
USB plugged in → phone unlocked, Clash Royale open → DND on → `adb devices`
shows `device` → start run → don't touch the phone.

## Modules
| Path | Role |
|---|---|
| `src/capture.py` | ADB screencap (phone) + legacy window capture |
| `src/controller/adb_input.py` | ADB serial/resolution resolution, tap mapping, two-tap deploy |
| `src/vision/` | Screen state, elixir, cards, tower HP, entity detection, state extractor |
| `src/env/clash_env.py` | Gymnasium env: 360-dim obs, action masking, rewards |
| `src/train.py` | MaskablePPO loop with between-match updates |
| `src/storage/replay_buffer.py` | HDF5 episode rollouts |
| `scripts/` | `calibrate.py`, `collect_frames.py`, `debug_overlay.py`, `run_random_agent.py` |

Repo: https://github.com/kundansawant/Tower — commit and push after every change set.
