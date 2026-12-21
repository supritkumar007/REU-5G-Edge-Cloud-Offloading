from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def build_ppo_observation(
    nodes: Sequence[Dict[str, Any]],
    gat_embeddings: np.ndarray,
    suitability: Sequence[float],
    task: Dict[str, Any],
) -> np.ndarray:
    """Flatten one fixed-order candidate graph into a MaskablePPO observation."""
    if len(nodes) != len(gat_embeddings):
        raise ValueError("PPO node and GAT embedding counts must match")
    rows = []
    for index, node in enumerate(nodes):
        current = [
            node.get("observed_utilization", node.get("utilization", 1.0)),
            node.get("observed_memory_utilization", node.get("memory_utilization") or 0.0),
            node.get("observed_queue", node.get("queue", 0.0)),
            (node.get("observed_bandwidth_mbps", node.get("bandwidth_mbps")) or 0.0) / 100.0,
            (node.get("observed_rtt_ms", node.get("rtt_ms")) or 0.0) / 100.0,
            float(node.get("active_requests", 0.0)) / 10.0,
            float(node.get("availability", False)),
        ]
        predicted = [
            node.get("predicted_utilization", node.get("utilization", 1.0)),
            node.get("predicted_memory_utilization", node.get("memory_utilization") or 0.0),
            node.get("predicted_queue", node.get("queue", 0.0)),
            (node.get("predicted_bandwidth_mbps", node.get("bandwidth_mbps")) or 0.0) / 100.0,
            (node.get("predicted_rtt_ms", node.get("rtt_ms")) or 0.0) / 100.0,
            node.get("resource_state", 1.0),
            float(suitability[index]),
        ]
        rows.append(np.concatenate([
            np.asarray(current + predicted, dtype=np.float32),
            np.asarray(gat_embeddings[index], dtype=np.float32),
        ]))
    task_features = np.asarray([
        float(task.get("task_flops", 0.0)) / 1e9,
        float(task.get("data_mb", 0.0)),
        float(task.get("deadline_ms", 0.0)) / 1000.0,
    ], dtype=np.float32)
    return np.concatenate([np.stack(rows).reshape(-1), task_features]).astype(np.float32)


class PPOEdgeScheduler:
    """Trained MaskablePPO adapter whose action space consists only of Edge nodes."""

    def __init__(self, checkpoint: Path | str | None = None):
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.policy = None
        self.status = "policy_unavailable"
        if self.checkpoint and self.checkpoint.exists():
            try:
                from sb3_contrib import MaskablePPO
                self.policy = MaskablePPO.load(str(self.checkpoint), device="cpu")
                self.status = "checkpoint_loaded"
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                self.status = f"checkpoint_load_failed:{type(exc).__name__}"

    def select(
        self,
        nodes: Sequence[Dict[str, Any]],
        observation: np.ndarray,
        feasible_mask: Sequence[bool],
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        mask = np.asarray(feasible_mask, dtype=bool)
        feasible_indices = np.flatnonzero(mask)
        if len(mask) != len(nodes):
            return None, {"status": self.status, "reason": "action_mask_size_mismatch", "feasible_mask": mask.tolist()}
        if not len(feasible_indices):
            return None, {"status": self.status, "reason": "no_feasible_edge_node", "feasible_mask": mask.tolist()}
        if self.policy is None:
            return None, {"status": self.status, "reason": "trained_ppo_checkpoint_required", "feasible_mask": mask.tolist()}
        if int(self.policy.action_space.n) != len(nodes):
            return None, {
                "status": self.status,
                "reason": "checkpoint_action_space_mismatch",
                "checkpoint_actions": int(self.policy.action_space.n),
                "node_count": len(nodes),
                "feasible_mask": mask.tolist(),
            }
        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        expected_shape = tuple(self.policy.observation_space.shape or ())
        if observation.shape != expected_shape:
            return None, {
                "status": self.status,
                "reason": "checkpoint_observation_shape_mismatch",
                "expected_shape": expected_shape,
                "actual_shape": observation.shape,
                "feasible_mask": mask.tolist(),
            }
        action, _ = self.policy.predict(
            observation,
            deterministic=True,
            action_masks=mask,
        )
        index = int(np.asarray(action).item())
        if index not in feasible_indices:
            return None, {"status": self.status, "reason": "ppo_action_masked", "action": index, "feasible_mask": mask.tolist()}
        return nodes[index], {"status": self.status, "action": index, "feasible_mask": mask.tolist()}
