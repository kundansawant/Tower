"""FR-B2: Elixir bar parser using HSV pixel thresholding along the 10-segment bar."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import ElixirBarConfig


class ElixirParser:
    """Reads current elixir (0.0 to 10.0) from normalized bar coordinates."""

    def __init__(self, bar_cfg: ElixirBarConfig) -> None:
        self.bar_cfg = bar_cfg

    def parse(self, frame_bgr: np.ndarray) -> float:
        """Estimate exact elixir [0.0, 10.0] by sampling the elixir bar in HSV space."""
        height, width = frame_bgr.shape[:2]
        x0 = max(0, min(width - 2, round(self.bar_cfg.x_start * (width - 1))))
        x1 = max(x0 + 1, min(width - 1, round(self.bar_cfg.x_end * (width - 1))))
        yc = max(2, min(height - 3, round(self.bar_cfg.y_center * (height - 1))))

        # Sample a 5-pixel vertical band centered on the elixir bar for noise robustness
        strip = frame_bgr[yc - 2 : yc + 3, x0 : x1 + 1]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)

        # Clash Royale elixir bar is bright magenta/purple (OpenCV H in [135, 172])
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        mask = (h >= 130) & (h <= 174) & (s >= 80) & (v >= 85)

        # Column is considered filled if at least 2 of 5 vertical pixels match elixir color
        filled_cols = np.count_nonzero(mask, axis=0) >= 2
        total_cols = filled_cols.shape[0]
        if total_cols == 0:
            return 0.0

        # Measure contiguous rightmost filled edge so divider ticks between segments don't undercount
        filled_indices = np.flatnonzero(filled_cols)
        if filled_indices.size == 0:
            return 0.0

        # Require a small density check to avoid isolated glare pixels triggering high elixir
        fill_density = float(filled_indices.size) / float(total_cols)
        edge_ratio = float(filled_indices[-1] + 1) / float(total_cols)
        if fill_density < 0.03:
            return 0.0

        # Blend edge position with density when edge is noisy; clamp to [0.0, 10.0]
        raw_elixir = min(edge_ratio, fill_density + 0.08) * 10.0
        return round(max(0.0, min(10.0, raw_elixir)), 2)
