from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Sequence

import numpy as np


def compare_edge_baselines(nodes: Sequence[Dict[str, Any]], cost_fn: Callable[[Dict[str, Any]], float], seed: int = 7) -> Dict[str, Dict[str, float]]:
    feasible = [node for node in nodes if node.get("availability", node.get("capacity", 0.0) > 0.0)]
    if not feasible:
        return {}
    oracle = min(feasible, key=cost_fn)
    min_queue = min(feasible, key=lambda node: float(node.get("queue", 0.0)))
    max_capacity = max(feasible, key=lambda node: float(node.get("capacity", 0.0)))
    random_node = np.random.default_rng(seed).choice(feasible)
    oracle_cost = cost_fn(oracle)
    return {
        "oracle": {"cost": float(oracle_cost), "regret": 0.0, "oracle_ratio": 1.0},
        "min_queue": {"cost": float(cost_fn(min_queue)), "regret": float(cost_fn(min_queue) - oracle_cost), "oracle_ratio": float(oracle_cost / max(cost_fn(min_queue), 1e-9))},
        "max_capacity": {"cost": float(cost_fn(max_capacity)), "regret": float(cost_fn(max_capacity) - oracle_cost), "oracle_ratio": float(oracle_cost / max(cost_fn(max_capacity), 1e-9))},
        "random": {"cost": float(cost_fn(random_node)), "regret": float(cost_fn(random_node) - oracle_cost), "oracle_ratio": float(oracle_cost / max(cost_fn(random_node), 1e-9))},
    }


def workload_levels() -> List[float]:
    return [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0]
