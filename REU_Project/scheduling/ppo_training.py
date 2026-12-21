from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from prediction.gru_model import GRUInference
from scheduling.ppo_environment import EdgeDecisionExample, EdgeNodeSchedulingEnv
from scheduling.ppo_scheduler import build_ppo_observation
from topology.gat_model import GATInference
from topology.topology_builder import build_adjacency, edge_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_ppo_examples(
    corpus_path: Path | str,
    testbed_config_path: Path | str,
    gru_checkpoint: Path | str,
    gat_checkpoint: Path | str,
    task: Dict[str, Any],
) -> Tuple[List[EdgeDecisionExample], np.ndarray]:
    from monitoring.monitor import load_testbed_config

    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    config = load_testbed_config(Path(testbed_config_path))
    calibration_path = PROJECT_ROOT / config.get("edge_latency_calibration", "config/edge_latency_calibration.yaml")
    calibration_data = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.suffix == ".json" else None
    if calibration_data is None:
        import yaml
        calibration_data = yaml.safe_load(calibration_path.read_text(encoding="utf-8")) or {}
    calibration = calibration_data.get("edge", {})
    calibration_payload_mb = float(calibration_data.get("payload_mb", 0.0))
    telemetry_nodes = [node for node in corpus.get("nodes", []) if node.get("available") and node.get("samples")]
    if len(telemetry_nodes) < 2:
        raise ValueError("PPO training requires measured history from at least two Edge services")
    node_count = len(telemetry_nodes)
    snapshot_count = min(len(node["samples"]) for node in telemetry_nodes)
    gru = GRUInference(gru_checkpoint)
    gat = GATInference(gat_checkpoint)
    examples: List[EdgeDecisionExample] = []
    timestamps: List[float] = []

    for index in range(10, snapshot_count):
        measured_nodes: List[Dict[str, Any]] = []
        predicted_nodes: List[Dict[str, Any]] = []
        predictions: List[Dict[str, Any]] = []
        for telemetry_node in telemetry_nodes:
            sample = dict(telemetry_node["samples"][index])
            node_id = str(telemetry_node["id"])
            node_calibration = calibration.get(node_id, {})
            current = {
                **sample,
                "id": node_id,
                "base_url": telemetry_node["base_url"],
                "rtt_ms": telemetry_node.get("current_probe_rtt_ms"),
                "capacity": 1.0,
                "availability": True,
                "calibrated_inference_latency_ms": node_calibration.get("latency_ms"),
                "calibration_payload_mb": calibration_payload_mb,
            }
            history = telemetry_node["samples"][max(0, index - 9):index + 1]
            prediction = gru.predict_node(history)
            prediction["rtt_ms"] = current.get("rtt_ms")
            predicted = dict(current)
            predicted.update({
                "observed_utilization": current.get("utilization"),
                "observed_memory_utilization": current.get("memory_utilization"),
                "observed_queue": current.get("queue"),
                "observed_bandwidth_mbps": current.get("bandwidth_mbps"),
                "observed_rtt_ms": current.get("rtt_ms"),
                "predicted_utilization": prediction["utilization"],
                "predicted_memory_utilization": prediction["memory_utilization"],
                "predicted_queue": prediction["queue"],
                "predicted_bandwidth_mbps": prediction["bandwidth_mbps"],
                "predicted_rtt_ms": prediction["rtt_ms"],
                "utilization": prediction["utilization"],
                "memory_utilization": prediction["memory_utilization"],
                "queue": prediction["queue"],
                "bandwidth_mbps": prediction["bandwidth_mbps"],
                "resource_state": prediction["resource_state"],
            })
            measured_nodes.append(current)
            predicted_nodes.append(predicted)
            predictions.append(prediction)

        adjacency, _ = build_adjacency(measured_nodes)
        gat_features = edge_features(measured_nodes, predictions)
        embeddings, suitability, _ = gat.represent(gat_features, adjacency)
        for node, score in zip(predicted_nodes, suitability):
            node["gat_suitability"] = float(score)
        observation = build_ppo_observation(predicted_nodes, embeddings, suitability, task)
        costs = []
        masks = []
        queues = []
        capacities = []
        deadlines_met = []
        for node in predicted_nodes:
            base_ms = node.get("calibrated_inference_latency_ms")
            calibrated_for_task = (
                base_ms is not None
                and calibration_payload_mb >= float(task.get("data_mb", 0.0))
            )
            utilization = float(node.get("utilization", 1.0))
            memory = float(node.get("memory_utilization", 1.0))
            queue = float(node.get("queue", 0.0))
            if calibrated_for_task:
                estimated_latency_ms = float(base_ms) * (1.0 + 0.35 * utilization + 0.1 * queue)
            elif float(node.get("bandwidth_mbps") or 0.0) > 0.0:
                upload_ms = float(task.get("data_mb", 0.0)) * 8.0 / float(node["bandwidth_mbps"]) * 1000.0
                estimated_latency_ms = upload_ms + (float(node.get("rtt_ms") or 0.0))
            else:
                estimated_latency_ms = float("inf")
            deadline_met = estimated_latency_ms <= float(task.get("deadline_ms", 1000.0))
            allowed = (
                bool(node.get("availability"))
                and float(node.get("capacity", 0.0)) > 0.0
                and utilization < 0.95
                and memory < 0.95
                and queue < 0.85
                and deadline_met
            )
            energy_proxy = 0.7 * utilization + 0.3 * memory
            suitability_penalty = 1.0 - float(node.get("gat_suitability", 0.5))
            cost = estimated_latency_ms / max(float(task.get("deadline_ms", 1000.0)), 1.0) + 0.2 * energy_proxy + 0.1 * suitability_penalty
            costs.append(float(cost))
            masks.append(allowed)
            queues.append(queue)
            compute_capacity = node.get("compute_capacity")
            capacities.append(float(compute_capacity) if compute_capacity is not None else float("nan"))
            deadlines_met.append(deadline_met)
        feasible_mask = np.asarray(masks, dtype=bool)
        if not feasible_mask.any():
            continue
        examples.append(EdgeDecisionExample(
            observation=observation,
            feasible_mask=feasible_mask,
            costs=np.asarray(costs, dtype=np.float32),
            queues=np.asarray(queues, dtype=np.float32),
            capacities=np.asarray(capacities, dtype=np.float32),
            deadlines_met=np.asarray(deadlines_met, dtype=bool),
            node_ids=[str(node["id"]) for node in predicted_nodes],
        ))
        timestamps.append(float(np.mean([node["samples"][index]["timestamp"] for node in telemetry_nodes])))

    if len(examples) < 10:
        raise ValueError(f"Only {len(examples)} feasible measured snapshots; need at least 10 for PPO train/test")
    return examples, np.asarray(timestamps, dtype=np.float64)


def evaluate_policies(examples: Sequence[EdgeDecisionExample], policy: Any, seed: int = 67) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    names = ("ppo", "oracle", "min_queue", "max_capacity", "random")
    costs: Dict[str, List[float]] = {name: [] for name in names}
    regrets: Dict[str, List[float]] = {name: [] for name in names}
    deadline_misses: Dict[str, List[float]] = {name: [] for name in names}
    action_counts: Dict[str, Dict[str, int]] = {name: {} for name in names}
    inference_ms: List[float] = []
    oracle_ratios: Dict[str, List[float]] = {name: [] for name in ("ppo", "min_queue", "max_capacity", "random")}
    queue_variation: List[float] = []
    capacity_observed = False
    for example in examples:
        allowed = np.flatnonzero(example.feasible_mask)
        oracle_index = int(allowed[np.argmin(example.costs[allowed])])
        queue_index = int(allowed[np.argmin(example.queues[allowed])])
        observed_capacity_indices = [index for index in allowed if np.isfinite(example.capacities[index])]
        capacity_available = bool(observed_capacity_indices)
        capacity_observed = capacity_observed or capacity_available
        capacity_index = int(observed_capacity_indices[np.argmax(example.capacities[observed_capacity_indices])]) if capacity_available else oracle_index
        queue_variation.append(float(np.ptp(example.queues[allowed])))
        random_index = int(rng.choice(allowed))
        started = time.perf_counter()
        action, _ = policy.predict(example.observation, deterministic=True, action_masks=example.feasible_mask)
        inference_ms.append((time.perf_counter() - started) * 1000.0)
        ppo_index = int(np.asarray(action).item())
        if not example.feasible_mask[ppo_index]:
            ppo_index = oracle_index
        choices = {
            "ppo": ppo_index,
            "oracle": oracle_index,
            "min_queue": queue_index,
            "random": random_index,
        }
        if capacity_available:
            choices["max_capacity"] = capacity_index
        oracle_cost = float(example.costs[oracle_index])
        for name, index in choices.items():
            costs[name].append(float(example.costs[index]))
            regrets[name].append(float(example.costs[index] - oracle_cost))
            deadline_misses[name].append(float(not example.deadlines_met[index]))
            node_id = example.node_ids[index]
            action_counts[name][node_id] = action_counts[name].get(node_id, 0) + 1
            if name != "oracle":
                oracle_ratios[name].append(oracle_cost / max(float(example.costs[index]), 1e-9))
    report: Dict[str, Any] = {
        "mean_cost": {name: float(np.mean(values)) for name, values in costs.items() if values},
        "mean_regret": {name: float(np.mean(values)) for name, values in regrets.items() if values},
        "oracle_ratio": {name: float(np.mean(values)) for name, values in oracle_ratios.items() if values},
        "deadline_miss_rate": {name: float(np.mean(values)) for name, values in deadline_misses.items() if values},
        "action_distribution": {name: values for name, values in action_counts.items() if costs[name]},
        "ppo_inference_mean_ms": float(np.mean(inference_ms)),
        "evaluation_samples": len(examples),
        "random_seed": seed,
    }
    if not capacity_observed:
        report["unavailable_baselines"] = {"max_capacity": "compute-capacity telemetry is not exposed by current Edge /metrics endpoints"}
    if all(value == 0.0 for value in queue_variation):
        report.setdefault("baseline_caveats", {})["min_queue"] = "queue was constant across feasible nodes in these measurements"
    return report


def train_ppo(
    examples: Sequence[EdgeDecisionExample],
    timestamps: Sequence[float],
    checkpoint: Path | str,
    *,
    timesteps: int = 30000,
    seed: int = 31,
    ent_coef: float = 0.01,
) -> Dict[str, Any]:
    """Train MaskablePPO with entropy regularization to prevent action collapse.

    ``ent_coef`` encourages the policy to maintain a diverse action distribution
    rather than collapsing onto a single Edge node. Higher values increase
    exploration entropy at the cost of convergence speed.
    """
    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:
        raise RuntimeError("Install sb3-contrib, stable-baselines3 and gymnasium to train MaskablePPO") from exc
    times = np.asarray(timestamps, dtype=np.float64)
    if len(times) != len(examples):
        raise ValueError("PPO timestamps and examples must have identical lengths")
    train_cut = float(np.quantile(times, 0.7))
    test_examples = [example for example, timestamp in zip(examples, times) if timestamp > train_cut]
    train_examples = [example for example, timestamp in zip(examples, times) if timestamp <= train_cut]
    if len(train_examples) < 5 or len(test_examples) < 2:
        raise ValueError("Chronological PPO split requires at least 5 train and 2 test snapshots")

    environment = EdgeNodeSchedulingEnv(train_examples, seed=seed)
    model = MaskablePPO(
        "MlpPolicy",
        environment,
        verbose=0,
        device="cpu",
        seed=seed,
        learning_rate=3e-4,
        n_steps=128,
        batch_size=64,
        gamma=0.95,
        ent_coef=ent_coef,
    )
    model.learn(total_timesteps=timesteps, progress_bar=False)
    metrics = evaluate_policies(test_examples, model, seed=seed + 1)
    metrics.update({
        "training_snapshots": len(train_examples),
        "chronological_test_snapshots": len(test_examples),
        "timesteps": timesteps,
        "ent_coef": ent_coef,
        "objective": "measured Edge inference latency plus CPU/memory resource-utilization proxy and GAT-suitability penalty",
        "energy_metric": "resource-utilization proxy; no joule/power meter is exposed by current testbed APIs",
        "trained_at_unix": time.time(),
    })
    output = Path(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
