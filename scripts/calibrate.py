"""Milestone 1 calibration script: verify ADB connectivity and tap coordinates."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running directly via `python scripts/calibrate.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.controller.adb_input import ADBController


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate RoyaleRL ADB tap coordinates on the connected device.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print calculated pixel targets without requiring a live ADB device.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.6,
        help="Seconds to pause between calibration taps so you can observe touch markers.",
    )
    parser.add_argument(
        "--deploy-test",
        action="store_true",
        help="Run a two-tap card deployment test (slot 0 -> friendly center tile (8, 22)).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    print(f"Canonical vision size: {cfg.emulator.target_width}x{cfg.emulator.target_height}")
    print(f"Configured ADB serial: {cfg.adb.serial}")

    with ADBController(cfg, dry_run=args.dry_run) as adb:
        if not adb.connect():
            print(
                "ERROR: Could not connect to ADB device. Enable USB debugging on the "
                "phone, accept the authorization prompt, and check `adb devices`."
            )
            return 1

        # After connect() the mapper uses the device's native resolution.
        mapper = adb.mapper
        print(f"Target ADB serial: {adb.resolved_serial}")
        print(f"Device viewport: {adb.device_width}x{adb.device_height}")

        print("\n[1/2] Calibrating 4 active card slots...")
        for slot in range(len(cfg.layout.card_slots)):
            px, py = mapper.card_slot_to_pixel(slot)
            print(f"  Card slot {slot} -> pixel ({px}, {py})")
            adb.tap(px, py)
            if not args.dry_run:
                time.sleep(args.delay)

        corners = [
            ("Top-Left", 0, 0),
            ("Top-Right", cfg.layout.grid_cols - 1, 0),
            ("Bottom-Left", 0, cfg.layout.grid_rows - 1),
            ("Bottom-Right", cfg.layout.grid_cols - 1, cfg.layout.grid_rows - 1),
        ]
        print("\n[2/2] Calibrating 18x32 arena corners...")
        for label, tx, ty in corners:
            px, py = mapper.tile_to_pixel(tx, ty)
            print(f"  {label} tile ({tx}, {ty}) -> pixel ({px}, {py})")
            adb.tap(px, py)
            if not args.dry_run:
                time.sleep(args.delay)

        if args.deploy_test:
            print("\n[Bonus] Running two-tap deployment test: slot 0 -> tile (8, 22)...")
            card_px, arena_px = adb.deploy_card(card_slot=0, tile_x=8, tile_y=22, is_spell=False)
            print(f"  Tapped card {card_px} then arena {arena_px}")

    print("\nCalibration complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
