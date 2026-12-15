"""Local HDF5 rollout buffer for storing match transitions with minimal RAM overhead."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np


@dataclass
class EpisodeRollout:
    """In-memory buffer for a single Clash Royale match (~1,800 ticks max)."""

    obs: List[np.ndarray]
    actions: List[np.ndarray]
    action_masks: List[np.ndarray]
    rewards: List[float]
    dones: List[bool]
    values: List[float]
    log_probs: List[float]

    def __init__(self) -> None:
        self.obs = []
        self.actions = []
        self.action_masks = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.log_probs = []

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        action_mask: np.ndarray,
        reward: float,
        done: bool,
        value: float = 0.0,
        log_prob: float = 0.0,
    ) -> None:
        """Append one 10 Hz transition step."""
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.int64))
        self.action_masks.append(np.asarray(action_mask, dtype=bool))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(float(value))
        self.log_probs.append(float(log_prob))

    def __len__(self) -> int:
        return len(self.rewards)


class HDF5ReplayBuffer:
    """Persists completed EpisodeRollouts locally into an HDF5 archive."""

    def __init__(self, path: str | Path = "data/replay_buffer.h5") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save_episode(
        self,
        episode_id: int,
        rollout: EpisodeRollout,
        metadata: Dict[str, float] | None = None,
    ) -> None:
        """Write one completed match rollout under group `episode_<id>`."""
        if len(rollout) == 0:
            return

        with h5py.File(self.path, "a") as h5f:
            grp_name = f"episode_{episode_id:06d}"
            if grp_name in h5f:
                del h5f[grp_name]
            grp = h5f.create_group(grp_name)
            grp.create_dataset("obs", data=np.stack(rollout.obs), compression="gzip", compression_opts=1)
            grp.create_dataset("actions", data=np.stack(rollout.actions))
            grp.create_dataset("action_masks", data=np.stack(rollout.action_masks))
            grp.create_dataset("rewards", data=np.asarray(rollout.rewards, dtype=np.float32))
            grp.create_dataset("dones", data=np.asarray(rollout.dones, dtype=bool))
            grp.create_dataset("values", data=np.asarray(rollout.values, dtype=np.float32))
            grp.create_dataset("log_probs", data=np.asarray(rollout.log_probs, dtype=np.float32))

            if metadata:
                for k, v in metadata.items():
                    grp.attrs[k] = float(v)

    def load_episode(self, episode_id: int) -> Dict[str, np.ndarray]:
        """Load one saved episode rollout as NumPy arrays."""
        grp_name = f"episode_{episode_id:06d}"
        with h5py.File(self.path, "r") as h5f:
            grp = h5f[grp_name]
            return {key: grp[key][:] for key in grp.keys()}

    def list_episodes(self) -> List[int]:
        """Return sorted list of stored episode IDs."""
        if not self.path.is_file():
            return []
        with h5py.File(self.path, "r") as h5f:
            ids = []
            for key in h5f.keys():
                if key.startswith("episode_"):
                    ids.append(int(key.split("_", 1)[1]))
            return sorted(ids)
