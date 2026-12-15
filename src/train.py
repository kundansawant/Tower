"""Module E: Local MaskablePPO self-learning loop with inter-match updates and telemetry."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import psutil
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.logger import configure as configure_sb3_logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.capture import create_capture
from src.config import AppConfig, load_config
from src.controller.adb_input import ADBController
from src.env.clash_env import ClashRoyaleEnv
from src.storage.replay_buffer import EpisodeRollout, HDF5ReplayBuffer
from src.vision.state_extractor import StateExtractor


def _mask_fn(env: ClashRoyaleEnv) -> np.ndarray:
    return env.action_masks()


def build_masked_env(
    cfg: AppConfig,
    match_mode: str = "training_camp",
    dry_run: bool = False,
) -> ActionMasker:
    """Construct ClashRoyaleEnv wrapped with sb3-contrib ActionMasker."""
    capture = create_capture(cfg)
    extractor = StateExtractor(cfg)
    adb = ADBController(cfg, dry_run=dry_run)
    base_env = ClashRoyaleEnv(cfg, capture=capture, extractor=extractor, adb=adb, match_mode=match_mode)
    return ActionMasker(base_env, _mask_fn)


def create_or_load_model(
    env: ActionMasker,
    cfg: AppConfig,
    checkpoint_path: Optional[str | Path] = None,
) -> MaskablePPO:
    """Create a lightweight [256, 256] CPU MaskablePPO model or load from checkpoint."""
    log_dir = Path(cfg.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        model = MaskablePPO.load(str(checkpoint_path), env=env, device="cpu")
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            policy_kwargs={"net_arch": list(cfg.training.net_arch)},
            tensorboard_log=str(log_dir / "tb"),
            verbose=0,
            device="cpu",
        )

    sb3_logger = configure_sb3_logger(str(log_dir / "tb"), ["tensorboard"])
    model.set_logger(sb3_logger)
    return model


def update_model_from_rollout(model: MaskablePPO, rollout: EpisodeRollout) -> None:
    """Run local MaskablePPO gradient updates strictly between matches (FR-E2)."""
    n_steps = len(rollout)
    if n_steps < 2:
        return

    buf = MaskableRolloutBuffer(
        buffer_size=n_steps,
        observation_space=model.observation_space,
        action_space=model.action_space,
        device=model.device,
        gae_lambda=model.gae_lambda,
        gamma=model.gamma,
        n_envs=1,
    )

    for idx in range(n_steps):
        ep_start = np.array([idx == 0], dtype=bool)
        obs = rollout.obs[idx][None, :]
        action = rollout.actions[idx][None, :]
        reward = np.array([rollout.rewards[idx]], dtype=np.float32)
        value = torch.tensor([rollout.values[idx]], dtype=torch.float32, device=model.device)
        log_prob = torch.tensor([rollout.log_probs[idx]], dtype=torch.float32, device=model.device)
        mask = rollout.action_masks[idx][None, :]
        buf.add(obs, action, reward, ep_start, value, log_prob, action_masks=mask)

    last_obs_t = torch.as_tensor(rollout.obs[-1][None, :], device=model.device)
    with torch.no_grad():
        last_val = model.policy.predict_values(last_obs_t).flatten()
    last_dones = np.array([rollout.dones[-1]], dtype=bool)
    buf.compute_returns_and_advantage(last_values=last_val, dones=last_dones)

    model.rollout_buffer = buf
    model.batch_size = min(64, n_steps)
    model._current_progress_remaining = 1.0
    model.train()


def run_episode(
    env: ActionMasker,
    model: MaskablePPO,
    eval_only: bool = False,
) -> Tuple[EpisodeRollout, Dict[str, float]]:
    """Play one live match with zero backprop during IN_BATTLE (<5ms policy inference)."""
    obs, _ = env.reset()
    rollout = EpisodeRollout()
    done = False
    ep_reward = 0.0
    last_info: Dict[str, float] = {"enemy_crowns": 0.0, "friendly_crowns": 0.0}

    while not done:
        mask = env.action_masks()
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=model.device)
        mask_t = torch.as_tensor(mask[None, :], dtype=torch.bool, device=model.device)

        with torch.no_grad():
            actions_t, values_t, log_probs_t = model.policy.forward(
                obs_t,
                deterministic=eval_only,
                action_masks=mask_t,
            )

        action = actions_t.cpu().numpy()[0]
        value = float(values_t.cpu().item())
        log_prob = float(log_probs_t.cpu().item())

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        rollout.add(obs, action, mask, float(reward), done, value=value, log_prob=log_prob)

        obs = next_obs
        ep_reward += float(reward)
        last_info = {
            "enemy_crowns": float(info.get("enemy_crowns", 0)),
            "friendly_crowns": float(info.get("friendly_crowns", 0)),
        }

    enemy_crowns = last_info["enemy_crowns"]
    friendly_crowns = last_info["friendly_crowns"]
    won = 1.0 if enemy_crowns > friendly_crowns else 0.0
    metrics = {
        "episode_reward": round(ep_reward, 4),
        "enemy_crowns": enemy_crowns,
        "friendly_crowns": friendly_crowns,
        "won": won,
        "steps": float(len(rollout)),
    }
    return rollout, metrics


def _append_csv_log(csv_path: Path, row: Dict[str, float | int]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def train_loop(
    env: ActionMasker,
    cfg: AppConfig,
    episodes: int = 200,
    eval_only: bool = False,
    checkpoint_path: Optional[str | Path] = None,
) -> MaskablePPO:
    """Run local match episodes, saving rollouts and updating policy between matches."""
    model = create_or_load_model(env, cfg, checkpoint_path=checkpoint_path)
    replay_buf = HDF5ReplayBuffer(cfg.training.replay_buffer_path)
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(cfg.training.log_dir) / "metrics.csv"

    recent_wins: list[float] = []
    for ep in range(1, episodes + 1):
        rollout, metrics = run_episode(env, model, eval_only=eval_only)
        recent_wins.append(metrics["won"])
        win_rate = sum(recent_wins[-20:]) / len(recent_wins[-20:])

        update_ms = 0.0
        if not eval_only:
            replay_buf.save_episode(ep, rollout, metadata=metrics)
            t0 = time.perf_counter()
            update_model_from_rollout(model, rollout)
            update_ms = (time.perf_counter() - t0) * 1000.0

            if ep % cfg.training.checkpoint_every_episodes == 0:
                save_path = ckpt_dir / f"royalerl_ep_{ep:04d}.zip"
                model.save(str(save_path))

        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        model.logger.record("rollout/episode_reward", metrics["episode_reward"])
        model.logger.record("rollout/win_rate_20", win_rate)
        model.logger.record("rollout/enemy_crowns", metrics["enemy_crowns"])
        model.logger.record("system/ram_mb", rss_mb)
        model.logger.dump(step=ep)

        _append_csv_log(
            csv_path,
            {
                "episode": ep,
                "steps": int(metrics["steps"]),
                "episode_reward": metrics["episode_reward"],
                "enemy_crowns": metrics["enemy_crowns"],
                "friendly_crowns": metrics["friendly_crowns"],
                "win_rate_20": round(win_rate, 3),
                "update_ms": round(update_ms, 1),
                "ram_mb": round(rss_mb, 1),
            },
        )
        print(
            f"[Ep {ep:03d}/{episodes}] steps={int(metrics['steps'])} rew={metrics['episode_reward']:+.2f} "
            f"crowns={int(metrics['enemy_crowns'])}-{int(metrics['friendly_crowns'])} "
            f"wr20={win_rate:.2f} upd={update_ms:.0f}ms RAM={rss_mb:.0f}MB"
        )

    if not eval_only:
        model.save(str(ckpt_dir / "royalerl_latest.zip"))
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or evaluate RoyaleRL MaskablePPO locally.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--episodes", type=int, default=200, help="Number of matches to run.")
    parser.add_argument("--mode", type=str, default="training_camp", choices=["training_camp", "ladder"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .zip checkpoint to resume/eval.")
    parser.add_argument("--eval-only", action="store_true", help="Run pure inference without policy updates.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    env = build_masked_env(cfg, match_mode=args.mode)
    try:
        train_loop(
            env,
            cfg,
            episodes=args.episodes,
            eval_only=args.eval_only,
            checkpoint_path=args.checkpoint,
        )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
