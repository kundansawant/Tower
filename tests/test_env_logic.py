"""Unit tests for Milestone 3 & 4: Gymnasium env, action masking, rewards, and HDF5 buffer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dataclasses import replace

from sb3_contrib.common.wrappers import ActionMasker

from scripts.run_random_agent import sample_valid_action
from src.config import load_config
from src.controller.adb_input import ADBController
from src.env.clash_env import OBS_DIM, ClashRoyaleEnv, build_observation, compute_step_reward
from src.storage.replay_buffer import EpisodeRollout, HDF5ReplayBuffer
from src.train import train_loop
from src.vision.entities import DetectedEntity
from src.vision.screen_state import ScreenState
from src.vision.state_extractor import GameState
from src.vision.tower_hp import TowerHP


class _DummyFrame:
    def __init__(self, image_bgr: np.ndarray) -> None:
        self.image_bgr = image_bgr
        self.timestamp = 0.0
        self.capture_ms = 1.0


class _DummyCapture:
    def __init__(self, count: int = 5) -> None:
        self.calls = 0
        self.count = count

    def lock_window(self) -> None:
        return None

    def grab(self, pace: bool = True, relock_if_missing: bool = True) -> Any:
        self.calls += 1
        return _DummyFrame(np.zeros((960, 540, 3), dtype=np.uint8))

    def close(self) -> None:
        return None


class _ScriptedExtractor:
    def __init__(self, states: list[GameState]) -> None:
        self.states = states
        self.idx = 0

    def reset_match_clock(self) -> None:
        self.idx = 0

    def extract(self, frame_bgr: np.ndarray, force_full: bool = False) -> GameState:
        st = self.states[min(self.idx, len(self.states) - 1)]
        self.idx += 1
        return st


def _make_state(
    screen_state: ScreenState = ScreenState.IN_BATTLE,
    elixir: float = 5.0,
    hand: list[str | None] | None = None,
    enemy_left: float = 1.0,
    enemy_right: float = 1.0,
    friendly_left: float = 1.0,
) -> GameState:
    return GameState(
        screen_state=screen_state,
        screen_confidence=0.95,
        elixir=elixir,
        hand_cards=hand or ["Knight", "Giant", "Arrows", "Musketeer"],
        next_card="Archers",
        tower_hp=TowerHP(friendly_left, 1.0, 1.0, enemy_left, 1.0, enemy_right),
        entities=[DetectedEntity(0, 1, 8, 22, (200, 500, 220, 510), 0.9, 0.85)],
        time_remaining_norm=0.75,
        vision_ms=3.5,
    )


def test_observation_vector_layout() -> None:
    cfg = load_config()
    state = _make_state(elixir=6.0)
    obs = build_observation(state, cfg)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.isclose(obs[0], 0.6)
    assert np.isclose(obs[1], 0.75)
    # Slot 0 = Knight (deck index 1), Next = Archers (deck index 4)
    assert obs[2 + 1] == 1.0
    assert obs[2 + 4 * 8 + 4] == 1.0


def test_action_masking_elixir_and_spells() -> None:
    cfg = load_config()
    # Elixir=3.5, no spells affordable -> only Knight(3) and NO_OP(4) valid; enemy side Y masked
    s_no_spell = _make_state(elixir=3.5, hand=["Knight", "Giant", "Fireball", "Musketeer"])
    env = ClashRoyaleEnv(
        cfg,
        capture=_DummyCapture(),
        extractor=_ScriptedExtractor([s_no_spell, s_no_spell]),
        adb=ADBController(cfg, dry_run=True),
    )
    env.reset()
    mask = env.action_masks()
    assert mask.shape == (5 + 18 + 32,)
    assert list(mask[:5]) == [True, False, False, False, True]
    # River row is 16 -> rows 0..15 masked when no spell is affordable and towers alive
    assert not mask[5 + 18 : 5 + 18 + 16].any()
    assert mask[5 + 18 + 16 :].all()

    # With Arrows(3) affordable at elixir=3.5 -> all 32 Y rows unlocked
    s_with_spell = _make_state(elixir=3.5, hand=["Knight", "Giant", "Arrows", "Musketeer"])
    env2 = ClashRoyaleEnv(
        cfg,
        capture=_DummyCapture(),
        extractor=_ScriptedExtractor([s_with_spell, s_with_spell]),
        adb=ADBController(cfg, dry_run=True),
    )
    env2.reset()
    mask2 = env2.action_masks()
    assert list(mask2[:5]) == [True, False, True, False, True]
    assert mask2[5 + 18 :].all()


def test_reward_math_dense_and_terminal() -> None:
    prev_hp = TowerHP(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    # 10% damage to enemy_left -> +0.50; 4% damage to friendly_left -> -0.20; elixir leak -> -0.01
    curr_hp = TowerHP(0.96, 1.0, 1.0, 0.90, 1.0, 1.0)
    r = compute_step_reward(prev_hp, curr_hp, elixir_before=10.0, action_slot=4, terminated=False)
    assert np.isclose(r, 0.50 - 0.20 - 0.01)

    # Enemy tower destroyed (10% -> 0%) and terminal win: +0.50 dmg + 5.0 crown + 20.0 win
    prev2 = TowerHP(1.0, 1.0, 1.0, 0.10, 1.0, 1.0)
    curr2 = TowerHP(1.0, 1.0, 1.0, 0.0, 1.0, 1.0)
    r2 = compute_step_reward(prev2, curr2, elixir_before=5.0, action_slot=0, terminated=True)
    assert np.isclose(r2, 0.50 + 5.0 + 20.0)


def test_env_episode_and_random_agent_sampling() -> None:
    cfg = load_config()
    states = [
        _make_state(ScreenState.MAIN_MENU),
        _make_state(ScreenState.IN_BATTLE, elixir=4.0),
        _make_state(ScreenState.IN_BATTLE, elixir=5.0, enemy_left=0.8),
        _make_state(ScreenState.MATCH_OVER, elixir=0.0, enemy_left=0.0),
    ]
    env = ClashRoyaleEnv(
        cfg,
        capture=_DummyCapture(),
        extractor=_ScriptedExtractor(states),
        adb=ADBController(cfg, dry_run=True),
    )
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,)

    rng = np.random.default_rng(1)
    done = False
    total_reward = 0.0
    while not done:
        mask = env.action_masks()
        action = sample_valid_action(mask, cfg.layout.grid_cols, cfg.layout.grid_rows, rng)
        _, rew, terminated, truncated, info = env.step(action)
        total_reward += rew
        done = terminated or truncated

    assert info["enemy_crowns"] == 1
    assert total_reward > 20.0


def test_hdf5_replay_buffer_round_trip(tmp_path: Path) -> None:
    buf_path = tmp_path / "test_buffer.h5"
    buf = HDF5ReplayBuffer(buf_path)
    rollout = EpisodeRollout()

    obs = np.ones(OBS_DIM, dtype=np.float32) * 0.25
    act = np.array([1, 8, 20], dtype=np.int64)
    mask = np.ones(55, dtype=bool)
    rollout.add(obs, act, mask, reward=1.5, done=False, value=0.4, log_prob=-1.2)
    rollout.add(obs, act, mask, reward=20.0, done=True, value=0.9, log_prob=-0.5)

    buf.save_episode(1, rollout, metadata={"episode_reward": 21.5})
    assert buf.list_episodes() == [1]

    loaded = buf.load_episode(1)
    assert loaded["obs"].shape == (2, OBS_DIM)
    assert loaded["actions"].shape == (2, 3)
    assert np.allclose(loaded["rewards"], [1.5, 20.0])


class _LoopingExtractor:
    def __init__(self, episode_states: list[GameState]) -> None:
        self.episode_states = episode_states
        self.idx = 0

    def reset_match_clock(self) -> None:
        self.idx = 0

    def extract(self, frame_bgr: np.ndarray, force_full: bool = False) -> GameState:
        st = self.episode_states[min(self.idx, len(self.episode_states) - 1)]
        self.idx += 1
        return st


def test_maskable_ppo_inter_match_training_and_eval(tmp_path: Path) -> None:
    base_cfg = load_config()
    cfg = replace(
        base_cfg,
        training=replace(
            base_cfg.training,
            checkpoint_every_episodes=2,
            replay_buffer_path=str(tmp_path / "buf.h5"),
            checkpoint_dir=str(tmp_path / "ckpts"),
            log_dir=str(tmp_path / "logs"),
        ),
    )

    episode_states = [
        _make_state(ScreenState.IN_BATTLE, elixir=5.0),
        _make_state(ScreenState.IN_BATTLE, elixir=6.0, enemy_left=0.8),
        _make_state(ScreenState.IN_BATTLE, elixir=4.0, enemy_left=0.4),
        _make_state(ScreenState.MATCH_OVER, elixir=0.0, enemy_left=0.0),
    ]
    base_env = ClashRoyaleEnv(
        cfg,
        capture=_DummyCapture(),
        extractor=_LoopingExtractor(episode_states),
        adb=ADBController(cfg, dry_run=True),
    )
    masked_env = ActionMasker(base_env, lambda e: e.action_masks())

    # Train 2 episodes -> triggers inter-match update + checkpoint at episode 2
    train_loop(masked_env, cfg, episodes=2, eval_only=False)
    ckpt = tmp_path / "ckpts" / "royalerl_ep_0002.zip"
    assert ckpt.is_file()
    assert (tmp_path / "logs" / "metrics.csv").is_file()
    assert HDF5ReplayBuffer(tmp_path / "buf.h5").list_episodes() == [1, 2]

    # Eval-only from saved checkpoint -> does not add episode 3 to HDF5 buffer
    train_loop(masked_env, cfg, episodes=1, eval_only=True, checkpoint_path=ckpt)
    assert HDF5ReplayBuffer(tmp_path / "buf.h5").list_episodes() == [1, 2]
