from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def build_adjacency(nodes: Sequence[Dict[str, Any]], neighbors_per_node: int = 2) -> Tuple[np.ndarray, str]:
    """Build a sparse RTT-neighbor graph with self-loops and a labeled fallback."""
    count = len(nodes)
    if count == 0:
        return np.zeros((0, 0), dtype=np.float32), "empty"
    adjacency = np.eye(count, dtype=np.float32)
    measured_rtt = [node.get("rtt_ms") for node in nodes]
    if all(value is not None for value in measured_rtt):
        for source in range(count):
            ranked = sorted(
                (target for target in range(count) if target != source),
                key=lambda target: abs(float(measured_rtt[source]) - float(measured_rtt[target])),
            )
            for target in ranked[: min(neighbors_per_node, count - 1)]:
                distance = abs(float(measured_rtt[source]) - float(measured_rtt[target]))
                adjacency[source, target] = 1.0 / (1.0 + distance)
        return adjacency, f"measured_rtt_knn_{neighbors_per_node}_self_loops"
    for index in range(count):
        adjacency[index, (index - 1) % count] = 1.0
        adjacency[index, (index + 1) % count] = 1.0
    return adjacency, "modeled_ring_topology"


def edge_features(nodes: Sequence[Dict[str, Any]], predictions: Sequence[Dict[str, Any]]) -> np.ndarray:
    features: List[List[float]] = []
    for node, prediction in zip(nodes, predictions):
        features.append([
            float(node.get("utilization", 1.0)),
            float(node.get("queue", 0.0)),
            float(node.get("bandwidth_mbps") or 0.0) / 100.0,
            float(node.get("rtt_ms") or 0.0) / 100.0,
            float(node.get("resource_state", 1.0)),
            float(prediction.get("utilization", node.get("utilization", 1.0))),
            float(prediction.get("queue", node.get("queue", 0.0))),
            float(prediction.get("bandwidth_mbps", node.get("bandwidth_mbps") or 0.0)) / 100.0,
            float(prediction.get("rtt_ms") or node.get("rtt_ms") or 0.0) / 100.0,
            float(node.get("capacity", 0.0)),
        ])
    return np.asarray(features, dtype=np.float32)
