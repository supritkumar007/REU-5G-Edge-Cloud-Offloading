from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class EdgeDecisionExample:
    observation: np.ndarray
    feasible_mask: np.ndarray
    costs: np.ndarray
    queues: np.ndarray
    capacities: np.ndarray
    deadlines_met: np.ndarray
    node_ids: List[str]


class EdgeNodeSchedulingEnv(gym.Env):
    """One-step measured-state Edge admission environment for MaskablePPO."""

    metadata = {"render_modes": []}

    def __init__(self, examples: Sequence[EdgeDecisionExample], seed: int = 41):
        if not examples:
            raise ValueError("PPO environment requires at least one feasible measured example")
        self.examples = list(examples)
        self.node_count = len(self.examples[0].node_ids)
        self.observation_dim = int(self.examples[0].observation.size)
        if any(len(example.node_ids) != self.node_count or example.observation.size != self.observation_dim for example in self.examples):
            raise ValueError("all PPO examples must have identical node and observation dimensions")
        self.action_space = spaces.Discrete(self.node_count)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_dim,),
            dtype=np.float32,
        )
        self.np_random = np.random.default_rng(seed)
        self.current: EdgeDecisionExample | None = None
        self.current_index = 0

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.current_index = int(self.np_random.integers(0, len(self.examples)))
        self.current = self.examples[self.current_index]
        return self.current.observation.copy(), {"snapshot_index": self.current_index}

    def action_masks(self) -> np.ndarray:
        if self.current is None:
            return np.zeros(self.node_count, dtype=bool)
        return self.current.feasible_mask.copy()

    def step(self, action: int):
        if self.current is None:
            raise RuntimeError("reset must be called before step")
        selected = int(action)
        allowed = 0 <= selected < self.node_count and bool(self.current.feasible_mask[selected])
        reward = -float(self.current.costs[selected]) if allowed else -10.0
        info = {
            "valid_action": allowed,
            "selected_index": selected,
            "selected_node": self.current.node_ids[selected] if 0 <= selected < self.node_count else None,
            "cost": float(self.current.costs[selected]) if allowed else None,
            "deadline_met": bool(self.current.deadlines_met[selected]) if allowed else False,
        }
        return self.current.observation.copy(), reward, True, False, info
