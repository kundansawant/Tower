"""FR-B3: Active hand (4 slots) + Next card classifier via normalized template matching."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import CardSpec, LayoutConfig


def _slugify(name: str) -> str:
    return name.lower().replace(".", "").replace(" ", "_")


class CardClassifier:
    """Identifies the 4 active cards in hand and the 1 upcoming next card."""

    def __init__(
        self,
        layout: LayoutConfig,
        deck: Tuple[CardSpec, ...],
        templates_dir: str | Path = "assets/templates/cards",
        threshold: float = 0.55,
        slot_box_size: Tuple[float, float] = (0.135, 0.115),
    ) -> None:
        self.layout = layout
        self.deck = deck
        self.templates_dir = Path(templates_dir)
        self.threshold = threshold
        self.slot_box_w, self.slot_box_h = slot_box_size
        self._templates: Dict[str, np.ndarray] = {}
        self.reload_templates()

    def reload_templates(self) -> None:
        """Load grayscale normalized card templates for each card in the configured deck."""
        self._templates.clear()
        if not self.templates_dir.exists():
            return

        for card in self.deck:
            slug = _slugify(card.name)
            for candidate in (self.templates_dir / f"{slug}.png", self.templates_dir / f"{card.name}.png"):
                if candidate.is_file():
                    img = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        self._templates[card.name] = self._normalize_patch(img)
                        break

    def add_template(self, card_name: str, patch_bgr_or_gray: np.ndarray) -> None:
        """Register a card template in memory (useful for tests or calibration)."""
        gray = (
            cv2.cvtColor(patch_bgr_or_gray, cv2.COLOR_BGR2GRAY)
            if patch_bgr_or_gray.ndim == 3
            else patch_bgr_or_gray
        )
        self._templates[card_name] = self._normalize_patch(gray)

    @staticmethod
    def _normalize_patch(gray: np.ndarray, size: Tuple[int, int] = (48, 56)) -> np.ndarray:
        """Resize and normalize brightness/contrast so darkened unaffordable cards still match."""
        resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        return cv2.equalizeHist(resized)

    def _crop_hand_slot(self, frame_bgr: np.ndarray, cx_norm: float, cy_norm: float) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        hw = int(self.slot_box_w * w * 0.5)
        hh = int(self.slot_box_h * h * 0.5)
        cx = int(cx_norm * (w - 1))
        cy = int(cy_norm * (h - 1))
        x0, x1 = max(0, cx - hw), min(w, cx + hw)
        y0, y1 = max(0, cy - hh), min(h, cy + hh)
        return frame_bgr[y0:y1, x0:x1]

    def _crop_next_slot(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        nx0, ny0, nx1, ny1 = self.layout.next_card_box
        x0, x1 = max(0, int(nx0 * (w - 1))), min(w, int(nx1 * (w - 1)))
        y0, y1 = max(0, int(ny0 * (h - 1))), min(h, int(ny1 * (h - 1)))
        return frame_bgr[y0:y1, x0:x1]

    def _match_patch(self, patch_bgr: np.ndarray) -> Tuple[Optional[str], float]:
        if patch_bgr.size == 0 or not self._templates:
            return None, 0.0

        gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) if patch_bgr.ndim == 3 else patch_bgr
        norm_patch = self._normalize_patch(gray)

        best_name: Optional[str] = None
        best_score = -1.0
        for name, tpl in self._templates.items():
            res = cv2.matchTemplate(norm_patch, tpl, cv2.TM_CCOEFF_NORMED)
            score = float(res[0, 0])
            if score > best_score:
                best_score = score
                best_name = name

        if best_score < self.threshold:
            return None, best_score
        return best_name, best_score

    def classify(self, frame_bgr: np.ndarray) -> Tuple[List[Optional[str]], Optional[str]]:
        """Return (hand_card_names[4], next_card_name) for the current frame."""
        hand: List[Optional[str]] = []
        for cx, cy in self.layout.card_slots:
            patch = self._crop_hand_slot(frame_bgr, cx, cy)
            name, _ = self._match_patch(patch)
            hand.append(name)

        next_patch = self._crop_next_slot(frame_bgr)
        next_name, _ = self._match_patch(next_patch)
        return hand, next_name
