"""Module C: Custom Gymnasium environment with Action Masking and Dense+Terminal Rewards."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Protocol, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.config import AppConfig, CardSpec
from src.controller.adb_input import ADBController
from src.vision.screen_state import ScreenState
from src.vision.state_extractor import GameState, StateExtractor
from src.vision.tower_hp import TowerHP

logger = logging.getLogger(__name__)

OBS_DIM = 360
MAX_OBS_ENTITIES = 24
COARSE_GRID_ROWS = 12
COARSE_GRID_COLS = 16


class FrameSource(Protocol):
    """Minimal capture interface for live ScreenCapture or test mocks."""

    def lock_window(self) -> Any: ...
    def grab(self, pace: bool = True, relock_if_missing: bool = True) -> Any: ...
    def close(self) -> None: ...


def build_observation(state: GameState, config: AppConfig) -> np.ndarray:
    """Encode a GameState snapshot into a fixed 360-float observation vector.

    Layout (360 floats total):
      [0]       Normalized elixir (0.0 - 1.0)
      [1]       Normalized match time remaining (0.0 - 1.0)
      [2:42]    One-hot 4 active hand cards + 1 next card (5 x 8 = 40)
      [42:48]   6 tower HP ratios (3 friendly, 3 enemy)
      [48:168]  Top 24 entities x 5 features: [unit_type_norm, team, x_norm, y_norm, hp_est]
      [168:360] Coarse 12x16 arena occupancy grid (192 floats in [-1.0, 1.0])
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)

    obs[0] = float(np.clip(state.elixir / 10.0, 0.0, 1.0))
    obs[1] = float(np.clip(state.time_remaining_norm, 0.0, 1.0))

    deck_index = {card.name: idx for idx, card in enumerate(config.deck)}
    deck_size = len(config.deck)
    slots = list(state.hand_cards[:4]) + [state.next_card]
    for slot_idx, card_name in enumerate(slots):
        if card_name in deck_index:
            obs[2 + slot_idx * deck_size + deck_index[card_name]] = 1.0

    obs[42:48] = np.asarray(state.tower_hp.as_vector(), dtype=np.float32)

    max_cols = max(1, config.layout.grid_cols - 1)
    max_rows = max(1, config.layout.grid_rows - 1)

    grid = np.zeros((COARSE_GRID_ROWS, COARSE_GRID_COLS), dtype=np.float32)
    for idx, ent in enumerate(state.entities[:MAX_OBS_ENTITIES]):
        base = 48 + idx * 5
        obs[base + 0] = float(np.clip(ent.unit_type_id / 64.0, 0.0, 1.0))
        obs[base + 1] = float(ent.team)
        obs[base + 2] = float(np.clip(ent.tile_x / max_cols, 0.0, 1.0))
        obs[base + 3] = float(np.clip(ent.tile_y / max_rows, 0.0, 1.0))
        obs[base + 4] = float(np.clip(ent.hp_est, 0.0, 1.0))

        gr = min(COARSE_GRID_ROWS - 1, int((ent.tile_y / config.layout.grid_rows) * COARSE_GRID_ROWS))
        gc = min(COARSE_GRID_COLS - 1, int((ent.tile_x / config.layout.grid_cols) * COARSE_GRID_COLS))
        grid[gr, gc] += float(ent.team) * 0.25

    obs[168:360] = np.clip(grid.reshape(-1), -1.0, 1.0)
    return obs


def compute_step_reward(
    prev_hp: TowerHP,
    curr_hp: TowerHP,
    elixir_before: float,
    action_slot: int,
    terminated: bool,
    tower_dead_threshold: float = 0.02,
) -> float:
    """Compute dense + terminal step reward per FR-C4."""
    reward = 0.0

    prev_f = (prev_hp.friendly_left, prev_hp.friendly_king, prev_hp.friendly_right)
    curr_f = (curr_hp.friendly_left, curr_hp.friendly_king, curr_hp.friendly_right)
    prev_e = (prev_hp.enemy_left, prev_hp.enemy_king, prev_hp.enemy_right)
    curr_e = (curr_hp.enemy_left, curr_hp.enemy_king, curr_hp.enemy_right)

    # Tower damage dealt (+0.05 per 1% HP removed) & crowns gained (+5.0 per tower destroyed)
    for p, c in zip(prev_e, curr_e):
        delta = max(0.0, p - c)
        reward += 5.0 * delta  # 0.05 * (delta * 100)
        if p > tower_dead_threshold and c <= tower_dead_threshold:
            reward += 5.0

    # Tower damage taken (-0.05 per 1% HP lost) & crowns lost (-5.0 per tower lost)
    for p, c in zip(prev_f, curr_f):
        delta = max(0.0, p - c)
        reward -= 5.0 * delta
        if p > tower_dead_threshold and c <= tower_dead_threshold:
            reward -= 5.0

    # Elixir leak penalty (-0.01 per tick sitting at 10.0 elixir without acting)
    if elixir_before >= 9.9 and action_slot == 4:
        reward -= 0.01

    # Terminal outcome (+20.0 win, -20.0 loss, 0.0 draw)
    if terminated:
        enemy_crowns = sum(1 for hp in curr_e if hp <= tower_dead_threshold)
        friendly_crowns = sum(1 for hp in curr_f if hp <= tower_dead_threshold)
        if enemy_crowns > friendly_crowns:
            reward += 20.0
        elif friendly_crowns > enemy_crowns:
            reward -= 20.0
        else:
            # Tiebreak by total remaining tower HP percentage if crowns are equal
            f_sum = sum(curr_f)
            e_sum = sum(curr_e)
            if f_sum > e_sum + 0.02:
                reward += 20.0
            elif e_sum > f_sum + 0.02:
                reward -= 20.0

    return float(round(reward, 5))


class ClashRoyaleEnv(gym.Env):
    """Gymnasium wrapper connecting Vision Engine and ADB Controller."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: AppConfig,
        capture: Optional[FrameSource] = None,
        extractor: Optional[StateExtractor] = None,
        adb: Optional[ADBController] = None,
        match_mode: str = "training_camp",
        max_episode_steps: int = 2400,
        reset_timeout_s: float = 45.0,
        allow_unknown_cards: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.capture = capture
        self.extractor = extractor or StateExtractor(config)
        self.adb = adb or ADBController(config)
        self.match_mode = match_mode
        self.max_episode_steps = max_episode_steps
        self.reset_timeout_s = reset_timeout_s
        self.allow_unknown_cards = allow_unknown_cards

        self.deck_by_name: Dict[str, CardSpec] = {c.name: c for c in config.deck}

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete(
            [5, config.layout.grid_cols, config.layout.grid_rows]
        )

        self._last_state: Optional[GameState] = None
        self._step_count: int = 0

    def _grab_state(self, pace: bool = True, force_full: bool = False) -> GameState:
        if self.capture is None:
            raise RuntimeError("No FrameSource configured on ClashRoyaleEnv.")
        grabbed = self.capture.grab(pace=pace)
        return self.extractor.extract(grabbed.image_bgr, force_full=force_full)

    def action_masks(self) -> np.ndarray:
        """Return flattened boolean mask of length 5 + 18 + 32 = 55 for MaskablePPO."""
        cols = self.config.layout.grid_cols
        rows = self.config.layout.grid_rows
        mask = np.zeros(5 + cols + rows, dtype=bool)

        # NO_OP (slot 4) and all X columns are always valid
        mask[4] = True
        mask[5 : 5 + cols] = True

        state = self._last_state
        if state is None:
            mask[5 + cols :] = True
            return mask

        affordable_spell = False
        for slot_idx in range(4):
            card_name = state.hand_cards[slot_idx] if slot_idx < len(state.hand_cards) else None
            if card_name and card_name in self.deck_by_name:
                spec = self.deck_by_name[card_name]
                if spec.cost <= state.elixir + 1e-6:
                    mask[slot_idx] = True
                    if spec.kind == "spell":
                        affordable_spell = True
            elif self.allow_unknown_cards and state.elixir >= 4.0:
                mask[slot_idx] = True

        if affordable_spell:
            mask[5 + cols :] = True
        else:
            # Restrict Y tiles to legal friendly/unlocked troop zone when no spell is affordable
            river_row = self.config.layout.river_row
            enemy_left_down = state.tower_hp.enemy_left <= 0.02
            enemy_right_down = state.tower_hp.enemy_right <= 0.02
            min_y = max(0, river_row - 5) if (enemy_left_down or enemy_right_down) else river_row
            mask[5 + cols + min_y :] = True

        return mask

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Navigate menus if needed and wait until IN_BATTLE begins."""
        super().reset(seed=seed)
        self._step_count = 0
        self.extractor.reset_match_clock()

        if self.capture is not None:
            self.capture.lock_window()
        self.adb.connect()

        deadline = time.perf_counter() + self.reset_timeout_s
        state = self._grab_state(pace=False)

        while state.screen_state != ScreenState.IN_BATTLE:
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"Timed out waiting for IN_BATTLE during reset (last state={state.screen_state.value})."
                )

            if state.screen_state == ScreenState.MATCH_OVER:
                self.adb.tap_menu("match_over_ok")
                time.sleep(1.0)
            elif state.screen_state == ScreenState.POPUP:
                self.adb.tap_menu("dismiss_popup")
                time.sleep(0.8)
            elif state.screen_state == ScreenState.MAIN_MENU:
                if self.match_mode == "training_camp":
                    self.adb.tap_menu("training_camp_menu")
                    time.sleep(0.6)
                    self.adb.tap_menu("training_camp_button")
                else:
                    self.adb.tap_menu("battle_button")
                time.sleep(1.2)
            else:
                # MATCHMAKING or UNKNOWN transition frame
                time.sleep(0.5)

            state = self._grab_state(pace=False)

        self._last_state = state
        obs = build_observation(state, self.config)
        return obs, {"screen_state": state.screen_state.value}

    def step(
        self, action: np.ndarray | Tuple[int, int, int]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one 10 Hz decision tick, return (obs, reward, terminated, truncated, info)."""
        assert self._last_state is not None, "Call reset() before step()."
        prev_state = self._last_state
        self._step_count += 1

        card_slot, tile_x, tile_y = int(action[0]), int(action[1]), int(action[2])

        if 0 <= card_slot < 4:
            card_name = (
                prev_state.hand_cards[card_slot]
                if card_slot < len(prev_state.hand_cards)
                else None
            )
            spec = self.deck_by_name.get(card_name) if card_name else None
            affordable = (spec is not None and spec.cost <= prev_state.elixir + 1e-6) or (
                spec is None and self.allow_unknown_cards
            )
            if affordable:
                is_spell = spec.kind == "spell" if spec is not None else False
                self.adb.deploy_card(
                    card_slot=card_slot,
                    tile_x=tile_x,
                    tile_y=tile_y,
                    is_spell=is_spell,
                    enemy_left_destroyed=prev_state.tower_hp.enemy_left <= 0.02,
                    enemy_right_destroyed=prev_state.tower_hp.enemy_right <= 0.02,
                )

        curr_state = self._grab_state(pace=True)
        self._last_state = curr_state

        terminated = curr_state.screen_state == ScreenState.MATCH_OVER
        truncated = (not terminated) and (self._step_count >= self.max_episode_steps)

        reward = compute_step_reward(
            prev_hp=prev_state.tower_hp,
            curr_hp=curr_state.tower_hp,
            elixir_before=prev_state.elixir,
            action_slot=card_slot,
            terminated=terminated,
        )

        obs = build_observation(curr_state, self.config)
        info = {
            "screen_state": curr_state.screen_state.value,
            "elixir": curr_state.elixir,
            "vision_ms": curr_state.vision_ms,
            "enemy_crowns": sum(1 for hp in curr_state.tower_hp.as_vector()[3:] if hp <= 0.02),
            "friendly_crowns": sum(1 for hp in curr_state.tower_hp.as_vector()[:3] if hp <= 0.02),
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Release capture and ADB handles."""
        if self.capture is not None:
            self.capture.close()
        self.adb.close()
