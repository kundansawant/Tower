"""Unit tests for Milestone 2 vision parsers and state extraction using synthetic 540x960 frames."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import load_config
from src.vision.cards import CardClassifier
from src.vision.elixir import ElixirParser
from src.vision.entities import OpenCVEntityDetector
from src.vision.screen_state import ScreenState, ScreenStateClassifier
from src.vision.state_extractor import StateExtractor
from src.vision.tower_hp import TowerHPReader


def _blank_frame() -> np.ndarray:
    return np.full((960, 540, 3), 35, dtype=np.uint8)


def test_elixir_parser_levels() -> None:
    cfg = load_config()
    parser = ElixirParser(cfg.layout.elixir_bar)
    eb = cfg.layout.elixir_bar

    # 0 elixir
    empty = _blank_frame()
    assert parser.parse(empty) == 0.0

    # 50% filled (~5.0 elixir)
    half = _blank_frame()
    x0 = round(eb.x_start * 539)
    x1 = round(eb.x_end * 539)
    yc = round(eb.y_center * 959)
    mid = x0 + (x1 - x0) // 2
    cv2.rectangle(half, (x0, yc - 4), (mid, yc + 4), (220, 40, 210), -1)
    assert 4.4 <= parser.parse(half) <= 5.6

    # 100% filled (~10.0 elixir)
    full = _blank_frame()
    cv2.rectangle(full, (x0, yc - 4), (x1, yc + 4), (220, 40, 210), -1)
    assert parser.parse(full) >= 9.6


def test_tower_hp_reader_ratios() -> None:
    cfg = load_config()
    reader = TowerHPReader(cfg.layout.tower_hp_bars)
    frame = _blank_frame()

    # Enemy left at ~50%, enemy king at 100%, friendly right at ~75%, others destroyed (0.0)
    for key, ratio, color in (
        ("enemy_left", 0.5, (25, 25, 230)),
        ("enemy_king", 1.0, (25, 25, 230)),
        ("friendly_right", 0.75, (230, 180, 30)),
    ):
        nx0, ny0, nx1, ny1 = cfg.layout.tower_hp_bars[key]
        x0, y0 = round(nx0 * 539), round(ny0 * 959)
        x1, y1 = round(nx1 * 539), round(ny1 * 959)
        cv2.rectangle(frame, (x0, y0), (x0 + round(ratio * (x1 - x0)), y1), color, -1)

    hp = reader.read(frame)
    assert 0.42 <= hp.enemy_left <= 0.58
    assert hp.enemy_king >= 0.95
    assert hp.enemy_right == 0.0
    assert 0.68 <= hp.friendly_right <= 0.82
    assert hp.friendly_left == 0.0
    assert hp.friendly_king == 0.0


def test_screen_state_classifier() -> None:
    clf = ScreenStateClassifier(templates_dir="nonexistent_dir", threshold=0.8)
    frame = _blank_frame()

    # Textured anchor patch so TM_CCOEFF_NORMED has non-zero variance
    rng = np.random.default_rng(42)
    anchor = rng.integers(30, 230, size=(40, 90, 3), dtype=np.uint8)
    clf.add_template(ScreenState.IN_BATTLE, anchor)

    state_empty, _ = clf.classify(frame)
    assert state_empty == ScreenState.UNKNOWN

    frame[60:100, 200:290] = anchor
    state_match, conf = clf.classify(frame)
    assert state_match == ScreenState.IN_BATTLE
    assert conf >= 0.95


def test_card_classifier_handles_darkened_unaffordable_card() -> None:
    cfg = load_config()
    clf = CardClassifier(cfg.layout, cfg.deck, templates_dir="nonexistent_dir", threshold=0.6)

    rng = np.random.default_rng(7)
    giant_tpl = rng.integers(40, 240, size=(64, 56, 3), dtype=np.uint8)
    knight_tpl = rng.integers(40, 240, size=(64, 56, 3), dtype=np.uint8)
    clf.add_template("Giant", giant_tpl)
    clf.add_template("Knight", knight_tpl)

    frame = _blank_frame()
    # Place darkened (50% brightness) Giant into slot 0 and Knight into slot 2
    for slot, tpl, scale in ((0, giant_tpl, 0.5), (2, knight_tpl, 1.0)):
        cx_n, cy_n = cfg.layout.card_slots[slot]
        cx, cy = int(cx_n * 539), int(cy_n * 959)
        hw = int(0.135 * 540 * 0.5)
        hh = int(0.115 * 960 * 0.5)
        patch = cv2.resize((tpl * scale).astype(np.uint8), (hw * 2, hh * 2))
        frame[cy - hh : cy + hh, cx - hw : cx + hw] = patch

    hand, _ = clf.classify(frame)
    assert hand[0] == "Giant"
    assert hand[2] == "Knight"


def test_opencv_entity_detector_excludes_towers_and_maps_tiles() -> None:
    cfg = load_config()
    detector = OpenCVEntityDetector(cfg)
    frame = _blank_frame()

    # Draw static tower HP bar (should be excluded by tower mask)
    nx0, ny0, nx1, ny1 = cfg.layout.tower_hp_bars["enemy_left"]
    cv2.rectangle(frame, (round(nx0 * 539), round(ny0 * 959)), (round(nx1 * 539), round(ny1 * 959)), (25, 25, 230), -1)

    # Draw 1 friendly unit bar and 1 enemy unit bar in the open arena
    cv2.rectangle(frame, (180, 500), (208, 507), (235, 190, 30), -1)
    cv2.rectangle(frame, (330, 300), (358, 307), (25, 30, 235), -1)

    entities = detector.detect(frame)
    teams = sorted(e.team for e in entities)
    assert teams == [-1, 1]
    for ent in entities:
        assert 0 <= ent.tile_x < 18
        assert 0 <= ent.tile_y < 32


def test_state_extractor_end_to_end() -> None:
    cfg = load_config()
    extractor = StateExtractor(cfg)
    frame = _blank_frame()
    state = extractor.extract(frame, force_full=True)
    assert state.screen_state == ScreenState.UNKNOWN
    assert state.vision_ms >= 0.0
    assert len(state.hand_cards) == 4
