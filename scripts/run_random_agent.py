"""Milestone 3 validation: run automated Training Camp matches using a random valid masked policy."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.capture import create_capture
from src.config import load_config
from src.controller.adb_input import ADBController
from src.env.clash_env import ClashRoyaleEnv
from src.vision.state_extractor import StateExtractor


def sample_valid_action(mask: np.ndarray, grid_cols: int, grid_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random valid (card_slot, tile_x, tile_y) from the flattened action mask."""
    card_mask = mask[:5]
    x_mask = mask[5 : 5 + grid_cols]
    y_mask = mask[5 + grid_cols : 5 + grid_cols + grid_rows]

    card = int(rng.choice(np.flatnonzero(card_mask)))
    tx = int(rng.choice(np.flatnonzero(x_mask)))
    ty = int(rng.choice(np.flatnonzero(y_mask)))
    return np.array([card, tx, ty], dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 10 Training Camp matches with a random masked policy.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of matches to run.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(args.seed)

    capture = create_capture(cfg)
    extractor = StateExtractor(cfg)
    adb = ADBController(cfg)
    env = ClashRoyaleEnv(cfg, capture=capture, extractor=extractor, adb=adb)

    try:
        for ep in range(1, args.episodes + 1):
            obs, _ = env.reset()
            done = False
            ep_reward = 0.0
            steps = 0

            while not done:
                mask = env.action_masks()
                action = sample_valid_action(mask, cfg.layout.grid_cols, cfg.layout.grid_rows, rng)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                steps += 1
                done = terminated or truncated

            rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
            print(
                f"[Episode {ep:02d}/{args.episodes}] steps={steps} reward={ep_reward:+.2f} "
                f"crowns={info['enemy_crowns']}-{info['friendly_crowns']} RAM={rss_mb:.0f}MB"
            )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
