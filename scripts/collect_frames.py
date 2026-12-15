"""Utility script to capture device screenshots for template cropping or local datasets."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.capture import create_capture
from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture frames from the configured capture source (ADB device by default).")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default="data/frames", help="Output directory for PNG frames.")
    parser.add_argument("--count", type=int, default=20, help="Number of frames to save.")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between saved frames.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with create_capture(cfg) as cap:
        cap.lock_window()
        for idx in range(args.count):
            frame = cap.grab(pace=False)
            filename = out_dir / f"frame_{int(time.time())}_{idx:04d}.png"
            cv2.imwrite(str(filename), frame.image_bgr)
            print(f"[{idx + 1}/{args.count}] Saved {filename} (capture {frame.capture_ms:.1f}ms)")
            if idx + 1 < args.count:
                time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
