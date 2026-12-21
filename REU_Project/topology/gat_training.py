from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from prediction.gru_model import GRUInference
from prediction.telemetry_data import chronological_masks
from topology.gat_model import GATNetwork
from topology.topology_builder import build_adjacency, edge_features


def build_gat_dataset(corpus_path: Path | str, gru_checkpoint: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    nodes_data = [node for node in corpus.get("nodes", []) if node.get("available") and node.get("samples")]
    if len(nodes_data) < 2:
        raise ValueError("GAT training requires at least two Edge services with measured history")
    sample_count = min(len(node["samples"]) for node in nodes_data)
    if sample_count < 12:
        raise ValueError("GAT training requires at least 12 aligned measured snapshots")

    gru = GRUInference(gru_checkpoint)
    node_histories: List[List[Dict[str, Any]]] = [[] for _ in nodes_data]
    feature_snapshots: List[np.ndarray] = []
    adjacency_snapshots: List[np.ndarray] = []
    target_snapshots: List[np.ndarray] = []
    timestamps: List[float] = []

    for time_index in range(sample_count - 1):
        current_nodes: List[Dict[str, Any]] = []
        predictions: List[Dict[str, Any]] = []
        for node_index, node_data in enumerate(nodes_data):
            current = dict(node_data["samples"][time_index])
            current["id"] = node_data["id"]
            current["base_url"] = node_data["base_url"]
            current["rtt_ms"] = node_data.get("current_probe_rtt_ms")
            current["capacity"] = 1.0
            current["availability"] = True
            current_nodes.append(current)
            history = node_data["samples"][:time_index + 1][-10:]
            prediction = gru.predict_node(history)
            prediction["rtt_ms"] = current.get("rtt_ms")
            predictions.append(prediction)

        adjacency, _ = build_adjacency(current_nodes)
        feature_snapshots.append(edge_features(current_nodes, predictions))
        adjacency_snapshots.append(adjacency)
        measured_cost = []
        for current in current_nodes:
            utilization = float(current.get("utilization") or 1.0)
            memory = float(current.get("memory_utilization") or 1.0)
            queue = float(current.get("queue") or 0.0)
            rtt = float(current.get("rtt_ms") or 0.0)
            resource_state = float(current.get("resource_state") or 1.0)
            measured_cost.append(
                0.40 * utilization
                + 0.25 * memory
                + 0.15 * min(queue / 5.0, 1.0)
                + 0.10 * min(rtt / 100.0, 1.0)
                + 0.10 * resource_state
            )
        target_snapshots.append(1.0 - np.asarray(measured_cost, dtype=np.float32))
        timestamps.append(float(np.mean([node_data["samples"][time_index]["timestamp"] for node_data in nodes_data])))

    return (
        np.stack(feature_snapshots).astype(np.float32),
        np.stack(adjacency_snapshots).astype(np.float32),
        np.stack(target_snapshots).astype(np.float32),
        [str(value) for value in timestamps],
    )


def _ranking_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    top1_matches = []
    regret = []
    correlations = []
    for predicted, target in zip(predictions, targets):
        selected = int(np.argmax(predicted))
        oracle = int(np.argmax(target))
        top1_matches.append(float(selected == oracle))
        regret.append(float(target[oracle] - target[selected]))
        predicted_order = np.argsort(np.argsort(predicted, kind="stable"), kind="stable").astype(np.float32)
        target_order = np.argsort(np.argsort(target, kind="stable"), kind="stable").astype(np.float32)
        if np.std(predicted_order) > 0 and np.std(target_order) > 0:
            correlations.append(float(np.corrcoef(predicted_order, target_order)[0, 1]))
        else:
            correlations.append(0.0)
    return {
        "top1_agreement": float(np.mean(top1_matches)),
        "mean_ranking_regret": float(np.mean(regret)),
        "mean_spearman_proxy": float(np.mean(correlations)),
    }


def train_gat(
    features: np.ndarray,
    adjacency: np.ndarray,
    targets: np.ndarray,
    timestamps: np.ndarray,
    checkpoint: Path | str,
    *,
    epochs: int = 250,
    patience: int = 25,
    learning_rate: float = 1e-3,
    seed: int = 23,
) -> Dict[str, Any]:
    if features.ndim != 3 or features.shape[2] != 10:
        raise ValueError("features must have shape [snapshots,nodes,10]")
    if adjacency.shape != (len(features), features.shape[1], features.shape[1]):
        raise ValueError("adjacency must have shape [snapshots,nodes,nodes]")
    if targets.shape != features.shape[:2] or len(timestamps) != len(features):
        raise ValueError("targets/timestamps do not align with graph snapshots")
    train_mask, validation_mask, test_mask = chronological_masks(timestamps)
    if min(train_mask.sum(), validation_mask.sum(), test_mask.sum()) < 2:
        raise ValueError("Each chronological GAT split must contain at least two graph snapshots")

    torch.manual_seed(seed)
    np.random.seed(seed)
    train_values = features[train_mask].reshape(-1, features.shape[2])
    mean = train_values.mean(axis=0).astype(np.float32)
    std = np.maximum(train_values.std(axis=0), 1e-5).astype(np.float32)
    normalized_features = (features - mean[None, None, :]) / std[None, None, :]
    feature_tensor = torch.tensor(normalized_features, dtype=torch.float32)
    adjacency_tensor = torch.tensor(adjacency, dtype=torch.float32)
    target_tensor = torch.tensor(targets, dtype=torch.float32)
    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    test_indices = np.flatnonzero(test_mask)

    model = GATNetwork()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_state = None
    best_val_loss = float("inf")
    stale_epochs = 0
    completed_epochs = 0

    def predictions_for(indices: np.ndarray) -> torch.Tensor:
        return torch.stack([
            model(feature_tensor[index], adjacency_tensor[index])[1]
            for index in indices
        ])

    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(train_indices)
        for index in order:
            optimizer.zero_grad()
            prediction = model(feature_tensor[index], adjacency_tensor[index])[1]
            target = target_tensor[index]
            pair_sign = torch.sign(target[:, None] - target[None, :])
            pair_mask = pair_sign != 0
            pairwise_loss = torch.nn.functional.softplus(
                -pair_sign[pair_mask] * (prediction[:, None] - prediction[None, :])[pair_mask]
            ).mean()
            loss = loss_fn(prediction, target) + 0.5 * pairwise_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prediction = predictions_for(validation_indices)
            val_loss = float(loss_fn(val_prediction, target_tensor[validation_indices]).item())
        completed_epochs = epoch + 1
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("GAT training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_prediction = predictions_for(test_indices).numpy()
    test_targets = targets[test_indices]
    difference = test_prediction - test_targets
    ranking = _ranking_metrics(test_prediction, test_targets)
    metrics: Dict[str, Any] = {
        "test_MSE": float(np.mean(difference ** 2)),
        "test_MAE": float(np.mean(np.abs(difference))),
        "test_RMSE": float(np.sqrt(np.mean(difference ** 2))),
        **ranking,
        "validation_MSE": best_val_loss,
        "snapshots": {"total": int(len(features)), "train": int(train_mask.sum()), "validation": int(validation_mask.sum()), "test": int(test_mask.sum())},
        "epochs_completed": completed_epochs,
        "target_definition": "measured current-state suitability proxy: weighted CPU, memory, queue, RTT and resource utilization",
        "topology_definition": "measured RTT two-nearest-neighbor adjacency with self-loops",
        "trained_at_unix": time.time(),
    }
    output = Path(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "normalizer_mean": mean.tolist(),
        "normalizer_std": std.tolist(),
        "hidden_size": 16,
        "metrics": metrics,
    }, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
