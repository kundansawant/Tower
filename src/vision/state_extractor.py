"""Aggregates all vision sub-modules into a unified GameState snapshot."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.config import AppConfig
from src.vision.cards import CardClassifier
from src.vision.elixir import ElixirParser
from src.vision.entities import DetectedEntity, EntityDetector, create_entity_detector
from src.vision.screen_state import ScreenState, ScreenStateClassifier
from src.vision.tower_hp import TowerHP, TowerHPReader


@dataclass(frozen=True)
class GameState:
    """Structured perception output for one decision tick."""

    screen_state: ScreenState
    screen_confidence: float
    elixir: float
    hand_cards: List[Optional[str]]
    next_card: Optional[str]
    tower_hp: TowerHP
    entities: List[DetectedEntity]
    time_remaining_norm: float
    vision_ms: float


class StateExtractor:
    """Runs lightweight CV perception on a 540x960 BGR frame."""

    def __init__(
        self,
        config: AppConfig,
        entity_detector: Optional[EntityDetector] = None,
        match_duration_s: float = 180.0,
    ) -> None:
        self.config = config
        self.match_duration_s = match_duration_s
        self._battle_start_ts: Optional[float] = None

        self.screen_classifier = ScreenStateClassifier(
            threshold=config.vision.template_match_threshold,
        )
        self.elixir_parser = ElixirParser(config.layout.elixir_bar)
        self.card_classifier = CardClassifier(config.layout, config.deck)
        self.tower_reader = TowerHPReader(config.layout.tower_hp_bars)
        self.entity_detector = entity_detector or create_entity_detector(config)

    def reset_match_clock(self) -> None:
        """Reset elapsed battle timer when a new match begins."""
        self._battle_start_ts = None

    def extract(self, frame_bgr: np.ndarray, force_full: bool = False) -> GameState:
        """Extract structured GameState from a 540x960 BGR image."""
        t0 = time.perf_counter()
        screen_state, screen_conf = self.screen_classifier.classify(frame_bgr)

        if screen_state == ScreenState.IN_BATTLE:
            if self._battle_start_ts is None:
                self._battle_start_ts = t0
            elapsed = t0 - self._battle_start_ts
            time_remaining_norm = max(0.0, min(1.0, 1.0 - (elapsed / self.match_duration_s)))
        else:
            if screen_state in (ScreenState.MAIN_MENU, ScreenState.MATCH_OVER):
                self._battle_start_ts = None
            time_remaining_norm = 1.0

        if screen_state == ScreenState.IN_BATTLE or force_full:
            elixir = self.elixir_parser.parse(frame_bgr)
            hand_cards, next_card = self.card_classifier.classify(frame_bgr)
            tower_hp = self.tower_reader.read(frame_bgr)
            entities = self.entity_detector.detect(frame_bgr)
        else:
            elixir = 0.0
            hand_cards = [None, None, None, None]
            next_card = None
            tower_hp = TowerHP(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            entities = []

        vision_ms = (time.perf_counter() - t0) * 1000.0
        return GameState(
            screen_state=screen_state,
            screen_confidence=screen_conf,
            elixir=elixir,
            hand_cards=hand_cards,
            next_card=next_card,
            tower_hp=tower_hp,
            entities=entities,
            time_remaining_norm=round(time_remaining_norm, 3),
            vision_ms=round(vision_ms, 2),
        )
