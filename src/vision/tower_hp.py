"""FR-B5: Tower HP estimator via fast HSV pixel width thresholding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class TowerHP:
    """Normalized health ratios [0.0, 1.0] for all 6 arena towers."""

    friendly_left: float
    friendly_king: float
    friendly_right: float
    enemy_left: float
    enemy_king: float
    enemy_right: float

    def as_vector(self) -> Tuple[float, float, float, float, float, float]:
        """Return fixed-order 6-float tuple (friendly 3, enemy 3)."""
        return (
            self.friendly_left,
            self.friendly_king,
            self.friendly_right,
            self.enemy_left,
            self.enemy_king,
            self.enemy_right,
        )


class TowerHPReader:
    """Estimates Crown and King Tower HP ratios without OCR overhead."""

    def __init__(self, tower_bars: Dict[str, Tuple[float, float, float, float]]) -> None:
        self.tower_bars = tower_bars

    @staticmethod
    def _measure_bar(roi_bgr: np.ndarray, is_enemy: bool) -> float:
        if roi_bgr.size == 0:
            return 0.0

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        if is_enemy:
            # Red / crimson enemy HP bar
            mask = ((h <= 12) | (h >= 165)) & (s >= 90) & (v >= 80)
        else:
            # Friendly HP bar: blue/cyan (Clash Royale) or green
            mask = (h >= 35) & (h <= 118) & (s >= 80) & (v >= 80)

        col_hits = np.count_nonzero(mask, axis=0) >= 1
        total_cols = col_hits.shape[0]
        if total_cols == 0:
            return 0.0

        filled_cols = int(np.count_nonzero(col_hits))
        if filled_cols <= 1:
            return 0.0
        return round(max(0.0, min(1.0, filled_cols / float(total_cols))), 3)

    def read(self, frame_bgr: np.ndarray) -> TowerHP:
        """Read all 6 tower HP ratios from the 540x960 BGR frame."""
        height, width = frame_bgr.shape[:2]
        ratios: Dict[str, float] = {}

        for key, (nx0, ny0, nx1, ny1) in self.tower_bars.items():
            x0 = max(0, min(width - 2, round(nx0 * (width - 1))))
            x1 = max(x0 + 1, min(width, round(nx1 * (width - 1))))
            y0 = max(0, min(height - 2, round(ny0 * (height - 1))))
            y1 = max(y0 + 1, min(height, round(ny1 * (height - 1))))
            roi = frame_bgr[y0:y1, x0:x1]
            ratios[key] = self._measure_bar(roi, is_enemy=key.startswith("enemy_"))

        return TowerHP(
            friendly_left=ratios.get("friendly_left", 0.0),
            friendly_king=ratios.get("friendly_king", 0.0),
            friendly_right=ratios.get("friendly_right", 0.0),
            enemy_left=ratios.get("enemy_left", 0.0),
            enemy_king=ratios.get("enemy_king", 0.0),
            enemy_right=ratios.get("enemy_right", 0.0),
        )
