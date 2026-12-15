"""FR-B1: Screen state classifier using lightweight OpenCV template matching."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


class ScreenState(str, Enum):
    """Supported Clash Royale UI states."""

    MAIN_MENU = "MAIN_MENU"
    MATCHMAKING = "MATCHMAKING"
    IN_BATTLE = "IN_BATTLE"
    MATCH_OVER = "MATCH_OVER"
    POPUP = "POPUP"
    UNKNOWN = "UNKNOWN"


class ScreenStateClassifier:
    """Classifies the current emulator screen using anchor UI templates."""

    def __init__(
        self,
        templates_dir: str | Path = "assets/templates/screens",
        threshold: float = 0.72,
    ) -> None:
        self.templates_dir = Path(templates_dir)
        self.threshold = threshold
        self._templates: Dict[ScreenState, List[np.ndarray]] = {s: [] for s in ScreenState if s != ScreenState.UNKNOWN}
        self.reload_templates()

    def reload_templates(self) -> None:
        """Load grayscale anchor templates grouped by ScreenState."""
        for state in self._templates:
            self._templates[state].clear()

        if not self.templates_dir.exists():
            return

        for state in list(self._templates.keys()):
            stem = state.value.lower()
            # Support either <state>.png or <state>/*.png
            direct = self.templates_dir / f"{stem}.png"
            if direct.is_file():
                img = cv2.imread(str(direct), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self._templates[state].append(img)

            subdir = self.templates_dir / stem
            if subdir.is_dir():
                for path in sorted(subdir.glob("*.png")):
                    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        self._templates[state].append(img)

    def add_template(self, state: ScreenState, template_bgr_or_gray: np.ndarray) -> None:
        """Register an in-memory anchor template (useful for tests or calibration)."""
        if state == ScreenState.UNKNOWN:
            raise ValueError("Cannot register template for UNKNOWN state")
        gray = (
            cv2.cvtColor(template_bgr_or_gray, cv2.COLOR_BGR2GRAY)
            if template_bgr_or_gray.ndim == 3
            else template_bgr_or_gray
        )
        self._templates[state].append(gray)

    def classify(self, frame_bgr: np.ndarray) -> Tuple[ScreenState, float]:
        """Return (best_matching_state, confidence) for a 540x960 BGR frame."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        h, w = gray.shape[:2]

        best_state = ScreenState.UNKNOWN
        best_score = 0.0

        for state, templates in self._templates.items():
            for tpl in templates:
                th, tw = tpl.shape[:2]
                if th > h or tw > w:
                    continue
                res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = float(max_val)
                    best_state = state

        if best_score < self.threshold:
            return ScreenState.UNKNOWN, best_score
        return best_state, best_score
