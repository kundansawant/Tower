# Product Requirements Document (PRD): RoyaleRL

**Project Name:** RoyaleRL — Autonomous Self-Learning Clash Royale Agent  
**Target IDE:** Antigravity IDE (Agentic Python Workspace)  
**Target Hardware:** Windows OS, Intel Core i3 (CPU-only / Integrated Graphics), 8 GB RAM  

---

## 1. Executive Summary & Goal

Build an autonomous, self-improving AI agent that plays Clash Royale 1v1 matches inside an Android emulator. Because Supercell does not provide a live gameplay API, the bot must operate like a human through a closed-loop **Reinforcement Learning (RL) + Computer Vision (CV)** pipeline:

1. **Perceive** the live battlefield via lightweight computer vision.
2. **Represent** the arena as a structured state vector.
3. **Decide** optimal card placements using a masked Reinforcement Learning policy.
4. **Act** by executing touch inputs via Android Debug Bridge (ADB).
5. **Learn** continuously from experience to improve win rate against the Clash Royale Trainer and Ladder.

The entire architecture is explicitly constrained and optimized for **100% local, low-resource inference and inter-match RL training on an Intel Core i3 / 8 GB RAM laptop** (no cloud or external GPU required).

---

## 2. Prerequisites & Tech Stack Checklist

Set up and verify these core components before scaffolding and running modules:

| Component | Recommended Tooling | Configuration / Notes |
| :--- | :--- | :--- |
| **Android Emulator** | BlueStacks 5 (Nougat 64-bit or Pie 64-bit) or LDPlayer 9 | Fixed `540x960` (9:16) resolution, `160` DPI, capped at `30 FPS` to minimize CPU/RAM load. |
| **Input Bridge** | ADB (`adb`) | Preferred over PyAutoGUI; sends touch events directly to the emulator in background mode without hijacking the Windows cursor. |
| **Screen Capture** | `mss` (or `adb exec-out screencap` via shared memory) | Targets sub-15ms frame grabs. |
| **CV — Cards & Elixir** | OpenCV (`cv2.matchTemplate`) + HSV thresholding | Near-zero compute overhead. |
| **CV — Troops & Towers** | YOLOv8-nano (`yolov8n`) via ONNX Runtime | Exported/quantized to ONNX for ~20–30 FPS CPU-only inference on an Intel i3. |
| **RL Framework** | PyTorch + Gymnasium + Stable-Baselines3 + `sb3-contrib` | Uses `MaskablePPO` so illegal actions (insufficient elixir, invalid tiles) are masked out. |
| **Replay & Training Strategy** | SQLite / HDF5 replay buffer | Collect `(state, action, reward, next_state)` transitions locally during matches and run lightweight PPO updates locally between matches. |

---

## 3. System Architecture

The application follows a decoupled, modular pipeline orchestrated by a central `GameLoop` controller:

```text
[Emulator (540x960 @ 30 FPS)]
       │  (1. Frame Capture via mss / ADB)
       ▼
[Vision Engine (ONNX YOLOv8n + OpenCV)] ──► Structured State Vector (JSON / NumPy)
       │
       ▼
[Gymnasium Env Wrapper] ──► Action Masking + Reward Calculator
       │
       ▼
[RL Agent (MaskablePPO)] ──► Action Tuple: (card_slot [0..3 | 4=NO_OP], grid_x [0..17], grid_y [0..31])
       │
       ▼
[ADB Action Controller] ──► Two-Tap Deploy on Emulator
       │
       ▼
[Experience Replay Buffer (SQLite / HDF5)] ──► Offline / Inter-Match Policy Training
```

### Target Module Layout

```text
.
├── PRD.md
└── src/
    ├── capture.py              # Module A: Window sync & fast screen capture
    ├── vision/                 # Module B: Screen state, elixir, cards, entities, tower HP
    ├── env/
    │   └── clash_env.py        # Module C: Gymnasium environment, masking, rewards
    ├── controller/
    │   └── adb_input.py        # Module D: ADB connection, tap mapping, menu navigation
    └── train.py                # Module E: MaskablePPO training, buffering, eval CLI
```

---

## 4. Functional Requirements

### Module A: Screen Capture & Window Synchronization (`src/capture.py`)
- **FR-A1 (Emulator Window Lock):** Automatically detect and lock onto the Android emulator window (`540x960` aspect ratio) using the Win32 API (`pygetwindow` / `win32gui`).
- **FR-A2 (Paced Frame Capture):** Capture frames at a target rate of `10 Hz` (`100ms` per decision tick) using `mss` to keep CPU utilization below `25%`.

### Module B: Game State & Vision Engine (`src/vision/`)
- **FR-B1 (Screen State Classifier):** Detect the current UI screen (`MAIN_MENU`, `MATCHMAKING`, `IN_BATTLE`, `MATCH_OVER`) using template matching on anchor UI icons (e.g., Battle button, Winner banner).
- **FR-B2 (Elixir Parser):** Sample pixel RGB/HSV values along the 10-segment elixir bar at fixed normalized coordinates to determine exact current elixir (`0.0` to `10.0`).
- **FR-B3 (Hand & Next Card Classifier):** Crop the 4 active card slots and 1 "Next" card slot; identify cards from the fixed 8-card training deck using fast histogram/template matching (`cv2.TM_CCOEFF_NORMED`).
- **FR-B4 (Arena Entity Detector):** Run an ONNX-quantized YOLOv8n model locally via ONNX Runtime to detect friendly units, enemy units, spells, and buildings, mapping their pixel bounding boxes onto Clash Royale's canonical `18 x 32` tile grid (with a zero-training local OpenCV team-bar/contour fallback when ONNX weights are not yet supplied).
- **FR-B5 (Tower HP Estimator):** Read Crown Tower and King Tower health bars via pixel width thresholding (green/red bar ratio) instead of heavy OCR to minimize per-frame latency.

### Module C: Gymnasium RL Environment (`src/env/clash_env.py`)
- **FR-C1 (Observation Space):** A flattened `Box` tensor (~250–400 floats) containing:
  - Normalized current elixir (`0.0–1.0`) and normalized match time remaining (`0.0–1.0`).
  - One-hot encoded 4 cards in hand + 1 next card (`5 x 8 = 40` dims).
  - 6 tower HP ratios (`3` friendly, `3` enemy).
  - Spatial grid encoding (`18 x 32` downsampled representation or top-$K$ nearest friendly/enemy unit vectors: `[unit_type_id, team, x, y, hp_est]`).
- **FR-C2 (Action Space):** `MultiDiscrete([5, 18, 32])`:
  - **Dimension 0 — Card slot:** `0, 1, 2, 3` = play corresponding card; `4` = `NO_OP` (wait and save elixir).
  - **Dimension 1 — Arena X tile:** `0` to `17`.
  - **Dimension 2 — Arena Y tile:** `0` to `31`.
- **FR-C3 (Invalid Action Masking):** Dynamically compute action masks to:
  - Mask out card slots whose elixir cost exceeds current elixir.
  - Mask out illegal deployment tiles (e.g., enemy side of the bridge before a lane tower is destroyed, unless the selected card is a Spell).
- **FR-C4 (Reward Function — Dense + Terminal):**
  - **Tower Damage Dealt:** `+0.05` per `1%` HP removed from enemy towers.
  - **Tower Damage Taken:** `-0.05` per `1%` HP lost on friendly towers.
  - **Crown Gained / Lost:** `+5.0` per enemy tower destroyed; `-5.0` per friendly tower lost.
  - **Elixir Leak Penalty:** `-0.01` per tick spent sitting at `10.0` elixir without acting.
  - **Match Outcome (Terminal):** `+20.0` for Win, `-20.0` for Loss, `0.0` for Draw.

### Module D: ADB Input Controller (`src/controller/adb_input.py`)
- **FR-D1 (ADB Connection):** Connect reliably to the emulator via `adb connect 127.0.0.1:5555`.
- **FR-D2 (Two-Tap Card Deployment):** Translate `(card_slot, tile_x, tile_y)` into exact screen pixel coordinates and execute a fast two-tap sequence (`adb shell input tap <card_x> <card_y>` followed by `adb shell input tap <arena_x> <arena_y>` within `40ms`). Two-tap deployment is preferred over drag-and-drop for speed and reliability.
- **FR-D3 (Automated Menu Navigation):** Detect post-match and menu screens to automatically tap `"OK"` after a match and `"Battle"` or `"Training Camp"` to start the next episode.

### Module E: Self-Learning & Training Pipeline (`src/train.py`)
- **FR-E1 (RL Algorithm):** Use `MaskablePPO` from `sb3-contrib` with a lightweight MLP policy (`[256, 256]` hidden layers) so CPU inference takes `< 5ms`.
- **FR-E2 (Training Safety & Stability):** Never run gradient backpropagation during an active live match (prevents frame drops and missed elixir ticks). Buffer all transitions locally during the match and run `model.learn()` locally during the ~10-second post-match menu cooldown.
- **FR-E3 (Checkpointing & Telemetry):**
  - Save model weights (`.zip`) every `10` matches.
  - Log win rate, average crowns, and episode reward to TensorBoard / CSV.
  - Provide a `--eval-only` CLI flag for pure inference mode without policy updates.

---

## 5. Non-Functional Requirements

- **Memory Footprint:** Total Python process RAM must stay under `2.5 GB` so Windows + Emulator fit comfortably within `8 GB` total system RAM.
- **Resilience:** Recover gracefully if the emulator lags, ADB disconnects, or unexpected UI popups appear (e.g., daily rewards, chest unlocks).
- **Deck Constraint (Phase 1):** Lock the training deck to a single versatile, low-spell-complexity 8-card deck for the first `500` episodes before generalizing:
  - `Giant`, `Knight`, `Musketeer`, `Mini P.E.K.K.A`, `Archers`, `Bomber`, `Arrows`, `Fireball`.

---

## 6. Phased Implementation Milestones

Execute development module by module in the following order:

1. **Milestone 1 — Scaffolding & ADB Control:**
   - Set up the repository structure and dependencies.
   - Verify ADB connection to the `540x960` emulator.
   - Run a calibration script that accurately taps all 4 card slots and arena corners.
2. **Milestone 2 — Vision & State Extraction:**
   - Implement the screen state classifier, elixir reader, card template matcher, entity detector (ONNX YOLOv8n), and tower HP estimator.
   - Build a debug overlay window displaying live detected tiles, entities, elixir, and tower HP bars.
3. **Milestone 3 — Custom Gymnasium Env & Random Agent:**
   - Wrap Vision + ADB into `ClashRoyaleEnv` with dynamic action masking and reward calculation.
   - Execute `10` automated Training Camp matches using a random valid masked policy.
4. **Milestone 4 — MaskablePPO Self-Learning Loop:**
   - Integrate `sb3-contrib` `MaskablePPO` and post-match replay buffer updates.
   - Train for `200+` Training Camp episodes while logging reward curves, crowns, and win rates.
