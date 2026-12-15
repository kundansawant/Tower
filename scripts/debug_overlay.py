"""Milestone 2 debug overlay: visualize 18x32 tiles, HP bars, elixir, cards, and entities."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.capture import create_capture
from src.config import AppConfig, load_config
from src.controller.adb_input import CoordinateMapper
from src.vision.state_extractor import GameState, StateExtractor


def build_synthetic_battle_frame(cfg: AppConfig) -> np.ndarray:
    """Create a synthetic 540x960 battle frame for offline overlay testing."""
    w, h = cfg.emulator.target_width, cfg.emulator.target_height
    frame = np.full((h, w, 3), 38, dtype=np.uint8)

    # Arena grass background
    ab = cfg.layout.arena_box
    ax0, ay0 = int(ab.x_min * (w - 1)), int(ab.y_min * (h - 1))
    ax1, ay1 = int(ab.x_max * (w - 1)), int(ab.y_max * (h - 1))
    frame[ay0:ay1, ax0:ax1] = (46, 118, 52)

    # River band
    river_y = int((ab.y_min + (cfg.layout.river_row / cfg.layout.grid_rows) * (ab.y_max - ab.y_min)) * (h - 1))
    cv2.rectangle(frame, (ax0, river_y - 12), (ax1, river_y + 12), (170, 120, 45), -1)

    # Draw 6.5 / 10 elixir bar (magenta BGR)
    eb = cfg.layout.elixir_bar
    ex0 = int(eb.x_start * (w - 1))
    ex1 = int(eb.x_end * (w - 1))
    ey = int(eb.y_center * (h - 1))
    fill_x = ex0 + int(0.65 * (ex1 - ex0))
    cv2.rectangle(frame, (ex0, ey - 6), (fill_x, ey + 6), (220, 40, 210), -1)

    # Draw tower HP bars (enemy red, friendly cyan-blue)
    for key, (nx0, ny0, nx1, ny1) in cfg.layout.tower_hp_bars.items():
        x0, y0 = int(nx0 * (w - 1)), int(ny0 * (h - 1))
        x1, y1 = int(nx1 * (w - 1)), int(ny1 * (h - 1))
        ratio = 0.75 if key == "enemy_left" else 1.0
        color = (30, 30, 230) if key.startswith("enemy_") else (230, 180, 30)
        cv2.rectangle(frame, (x0, y0), (x0 + int(ratio * (x1 - x0)), y1), color, -1)

    # Draw 1 friendly & 1 enemy unit HP indicator inside arena
    cv2.rectangle(frame, (170, 500), (198, 507), (235, 190, 30), -1)  # Friendly
    cv2.rectangle(frame, (340, 290), (368, 297), (30, 35, 235), -1)   # Enemy
    return frame


def render_overlay(
    frame_bgr: np.ndarray,
    state: GameState,
    cfg: AppConfig,
    capture_ms: float = 0.0,
) -> np.ndarray:
    """Draw grid, tower HP bars, elixir, cards, entities, and telemetry on a copy of frame_bgr."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    mapper = CoordinateMapper(cfg.layout, w, h)
    ab = cfg.layout.arena_box

    ax0, ay0 = mapper.norm_to_pixel(ab.x_min, ab.y_min)
    ax1, ay1 = mapper.norm_to_pixel(ab.x_max, ab.y_max)

    # 18x32 arena grid
    for col in range(cfg.layout.grid_cols + 1):
        nx = ab.x_min + (col / cfg.layout.grid_cols) * (ab.x_max - ab.x_min)
        px, _ = mapper.norm_to_pixel(nx, 0.0)
        cv2.line(vis, (px, ay0), (px, ay1), (75, 75, 75), 1)
    for row in range(cfg.layout.grid_rows + 1):
        ny = ab.y_min + (row / cfg.layout.grid_rows) * (ab.y_max - ab.y_min)
        _, py = mapper.norm_to_pixel(0.0, ny)
        color = (0, 220, 255) if row == cfg.layout.river_row else (75, 75, 75)
        cv2.line(vis, (ax0, py), (ax1, py), color, 1)

    # Tower HP bars
    hp_dict = {
        "enemy_left": state.tower_hp.enemy_left,
        "enemy_king": state.tower_hp.enemy_king,
        "enemy_right": state.tower_hp.enemy_right,
        "friendly_left": state.tower_hp.friendly_left,
        "friendly_king": state.tower_hp.friendly_king,
        "friendly_right": state.tower_hp.friendly_right,
    }
    for key, (nx0, ny0, nx1, ny1) in cfg.layout.tower_hp_bars.items():
        p0 = mapper.norm_to_pixel(nx0, ny0)
        p1 = mapper.norm_to_pixel(nx1, ny1)
        cv2.rectangle(vis, p0, p1, (0, 255, 0), 1)
        cv2.putText(
            vis,
            f"{int(hp_dict[key] * 100)}%",
            (p0[0], max(12, p0[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
        )

    # Card slots & next card
    for idx in range(len(cfg.layout.card_slots)):
        cx, cy = mapper.card_slot_to_pixel(idx)
        cv2.circle(vis, (cx, cy), 8, (0, 255, 255), 2)
        label = state.hand_cards[idx] or "?"
        cv2.putText(vis, label, (cx - 28, cy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    nx0, ny0, nx1, ny1 = cfg.layout.next_card_box
    cv2.rectangle(vis, mapper.norm_to_pixel(nx0, ny0), mapper.norm_to_pixel(nx1, ny1), (255, 200, 0), 1)

    # Detected arena entities
    for ent in state.entities:
        x0, y0, x1, y1 = ent.bbox_px
        color = (255, 160, 0) if ent.team > 0 else (0, 70, 255)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        cv2.putText(
            vis,
            f"({ent.tile_x},{ent.tile_y})",
            (x0, max(12, y0 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
        )

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    cv2.rectangle(vis, (0, 0), (w, 48), (15, 15, 15), -1)
    cv2.putText(
        vis,
        f"State: {state.screen_state.value} ({state.screen_confidence:.2f}) | Elixir: {state.elixir:.1f}",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
    )
    cv2.putText(
        vis,
        f"Cap: {capture_ms:.1f}ms | Vis: {state.vision_ms:.1f}ms | Ent: {len(state.entities)} | RAM: {rss_mb:.0f}MB",
        (8, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (140, 255, 140),
        1,
    )
    return vis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live CV debug overlay for RoyaleRL.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--synthetic", action="store_true", help="Render synthetic battle frame without an emulator.")
    parser.add_argument("--image", type=str, default=None, help="Run overlay once on a saved screenshot path.")
    parser.add_argument("--save-out", type=str, default=None, help="Save rendered overlay image and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    extractor = StateExtractor(cfg)

    if args.synthetic or args.image:
        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                print(f"ERROR: Could not read image: {args.image}")
                return 1
            frame = cv2.resize(frame, (cfg.emulator.target_width, cfg.emulator.target_height))
        else:
            frame = build_synthetic_battle_frame(cfg)

        state = extractor.extract(frame, force_full=True)
        overlay = render_overlay(frame, state, cfg)
        print(
            f"Overlay OK | elixir={state.elixir} | enemy_left_hp={state.tower_hp.enemy_left} "
            f"| entities={len(state.entities)} | vision_ms={state.vision_ms}"
        )
        if args.save_out:
            out_path = Path(args.save_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), overlay)
            print(f"Saved overlay preview to {out_path}")
        else:
            cv2.imshow("RoyaleRL Debug Overlay (press any key to close)", overlay)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 0

    with create_capture(cfg) as cap:
        cap.lock_window()
        print("Streaming live debug overlay. Press 'q' in the overlay window to quit.")
        while True:
            grabbed = cap.grab(pace=True)
            state = extractor.extract(grabbed.image_bgr, force_full=True)
            overlay = render_overlay(grabbed.image_bgr, state, cfg, capture_ms=grabbed.capture_ms)
            cv2.imshow("RoyaleRL Debug Overlay", overlay)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
