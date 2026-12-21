from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from execution.executors import execute_task
from monitoring.monitor import UnifiedMonitor
from optimization.milp_solver import TierMILP
from prediction.gru_model import GRUInference, regression_metrics
from prediction.cache import PredictionCache, PredictionSnapshot
from scheduling.ppo_scheduler import PPOEdgeScheduler, build_ppo_observation
from scheduling.safety import SafetyLayer
from topology.gat_model import GATInference
from topology.topology_builder import build_adjacency, edge_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEBUG_LAST: Dict[str, Any] = {}
MultiObjectiveMILP = TierMILP
SafetyFeasibilityLayer = SafetyLayer


class REUDecisionLogger:
    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []

    def log(self, stage: str, payload: Dict[str, Any]) -> None:
        self.entries.append({"stage": stage, **payload})

    def summary(self) -> Dict[str, Any]:
        return {"entries": self.entries}


def build_task(data_mb: float = 1.5, task_flops: float = 1.2e9, deadline_ms: float = 1000.0) -> Dict[str, Any]:
    return {
        "task_id": f"task-{time.time_ns()}",
        "data_mb": float(data_mb),
        "task_flops": float(task_flops),
        "deadline_ms": float(deadline_ms),
        "bandwidth_mbps": 20.0,
    }


def evaluate_gru(predictions: Sequence[Sequence[float]], targets: Sequence[Sequence[float]]) -> Dict[str, float]:
    return regression_metrics(predictions, targets)


def evaluate_system(
    latencies: Sequence[float],
    deadlines: Sequence[float],
    throughput: Sequence[float],
    utilization: Sequence[float],
) -> Dict[str, float]:
    lat = np.asarray(latencies, dtype=np.float32)
    dl = np.asarray(deadlines, dtype=np.float32)
    return {
        "latency_mean": float(np.mean(lat)),
        "p95_latency_ms": float(np.percentile(lat * 1000.0, 95)),
        "deadline_miss_rate": float(np.mean(lat > dl)),
        "throughput": float(np.mean(np.asarray(throughput, dtype=np.float32))),
        "resource_utilization": float(np.mean(np.asarray(utilization, dtype=np.float32))),
    }


def _edge_latency(task: Dict[str, Any], node: Dict[str, Any]) -> float:
    return TierMILP(task, {"edge": [node]})._latency(node, "edge")


@lru_cache(maxsize=2)
def _load_gru(path: str) -> GRUInference:
    return GRUInference(path)


@lru_cache(maxsize=2)
def _load_gat(path: str) -> GATInference:
    return GATInference(path)


def refresh_prediction_cache(monitor: Any, cache: PredictionCache) -> PredictionSnapshot:
    """Refresh live state, trained GRU predictions, and trained GAT graph features."""
    config = getattr(monitor, "config", {})
    model_paths = config.get("model_paths", {}) if isinstance(config, dict) else {}
    metrics_start = time.perf_counter()
    state = monitor.collect()
    metrics_time = time.perf_counter() - metrics_start
    edge_nodes = state.get("edge", [])

    gru = _load_gru(str(PROJECT_ROOT / model_paths.get("gru", "models/gru/gru_checkpoint.pt")))
    gru_start = time.perf_counter()
    predictions = []
    for node in edge_nodes:
        history = node.get("history") or [node]
        prediction = gru.predict_node(history)
        prediction["rtt_ms"] = node.get("rtt_ms")
        predictions.append(prediction)
    gru_time = time.perf_counter() - gru_start

    gat_start = time.perf_counter()
    adjacency, topology_status = build_adjacency(edge_nodes)
    features = edge_features(edge_nodes, predictions)
    gat = _load_gat(str(PROJECT_ROOT / model_paths.get("gat", "models/gat/gat_checkpoint.pt")))
    if edge_nodes:
        embeddings, suitability, gat_status = gat.represent(features, adjacency)
    else:
        embeddings = np.zeros((0, 10), dtype=np.float32)
        suitability = np.zeros((0,), dtype=np.float32)
        gat_status = "not_run_no_edge_nodes"
    gat_time = time.perf_counter() - gat_start

    snapshot = PredictionSnapshot(
        state=state,
        predictions=predictions,
        embeddings=embeddings,
        suitability=suitability,
        refreshed_at=time.time(),
        refresh_overhead={"T_state": metrics_time, "T_GRU": gru_time, "T_GAT": gat_time},
        gru_status=gru.status,
        gat_status=gat_status,
        topology_status=topology_status,
    )
    cache.publish(snapshot)
    return snapshot


def process_reu_task(task: Dict[str, Any], monitor: Optional[Any] = None, cache: Optional[PredictionCache] = None) -> Dict[str, Any]:
    """Run Monitoring -> GRU -> GAT -> tier MILP -> PPO -> Safety -> Execution."""
    arrival_time = time.time()
    monitor = monitor or UnifiedMonitor()
    logger = REUDecisionLogger()
    config = getattr(monitor, "config", {})
    model_paths = config.get("model_paths", {}) if isinstance(config, dict) else {}
    snapshot = cache.get() if cache and not cache.is_stale() else None
    cache_hit = snapshot is not None
    if snapshot is None:
        if cache:
            snapshot = refresh_prediction_cache(monitor, cache)
        else:
            temporary_cache = PredictionCache(refresh_interval_s=0.0)
            snapshot = refresh_prediction_cache(monitor, temporary_cache)
    state = snapshot.state
    predictions = snapshot.predictions
    embeddings = snapshot.embeddings
    suitability = snapshot.suitability
    edge_nodes = state.get("edge", [])
    metrics_time = snapshot.refresh_overhead["T_state"] if snapshot is not None else 0.0
    if cache_hit:
        metrics_time = 0.0
        gru_time = 0.0
        gat_time = 0.0
    else:
        gru_time = float(snapshot.refresh_overhead["T_GRU"])
        gat_time = float(snapshot.refresh_overhead["T_GAT"])
    topology_status = snapshot.topology_status
    gru_status = snapshot.gru_status
    gat_status = snapshot.gat_status
    logger.log("Monitoring", {
        "collected_at": state.get("collected_at"),
        "edge_available": sum(bool(node.get("availability")) for node in edge_nodes),
        "cloud_available": bool((state.get("cloud") or [{}])[0].get("availability")),
        "ran_state": state.get("ran"),
    })
    logger.log("GRU", {"prediction": predictions, "model_status": gru_status, "time_s": gru_time})
    logger.log("GAT", {
        "topology_status": topology_status,
        "model_status": gat_status,
        "suitability": suitability.tolist(),
        "time_s": gat_time,
    })

    predicted_nodes = []
    for node, prediction, score in zip(edge_nodes, predictions, suitability):
        predicted_node = dict(node)
        predicted_node.update({
            "observed_utilization": node.get("utilization"),
            "observed_memory_utilization": node.get("memory_utilization"),
            "observed_queue": node.get("queue"),
            "observed_bandwidth_mbps": node.get("bandwidth_mbps"),
            "observed_rtt_ms": node.get("rtt_ms"),
            "predicted_utilization": prediction["utilization"],
            "predicted_memory_utilization": prediction["memory_utilization"],
            "predicted_queue": prediction["queue"],
            "predicted_bandwidth_mbps": prediction["bandwidth_mbps"],
            "predicted_rtt_ms": prediction["rtt_ms"],
        })
        predicted_node.update({
            "utilization": prediction["utilization"],
            "memory_utilization": prediction["memory_utilization"],
            "queue": prediction["queue"],
            "bandwidth_mbps": prediction["bandwidth_mbps"],
            "rtt_ms": prediction["rtt_ms"],
            "resource_state": prediction["resource_state"],
            "gat_suitability": float(score),
        })
        predicted_nodes.append(predicted_node)

    predicted_state = {"local": state.get("local", {}), "edge": predicted_nodes, "cloud": state.get("cloud", [])}
    milp_start = time.perf_counter()
    tier_decision = TierMILP(task, predicted_state, predicted_nodes).solve()
    milp_time = time.perf_counter() - milp_start
    logger.log("MILP", {"decision": tier_decision, "time_s": milp_time})

    final_tier = tier_decision["tier_decision"]
    final_node: Optional[Dict[str, Any]] = None
    ppo_info: Dict[str, Any] = {"invoked": False}
    fallback: Optional[str] = None
    ppo_time = 0.0
    safety_time = 0.0

    if final_tier == "edge":
        ppo_start = time.perf_counter()
        ppo = PPOEdgeScheduler(PROJECT_ROOT / model_paths.get("ppo", "models/ppo/ppo_policy.zip"))
        feasible_ids = {item["id"] for item in tier_decision["feasible_edge_nodes"]}
        feasible_mask = [node.get("id") in feasible_ids for node in predicted_nodes]
        ppo_observation = build_ppo_observation(predicted_nodes, embeddings.astype(np.float32), suitability, task)
        final_node, ppo_info = ppo.select(predicted_nodes, ppo_observation, feasible_mask)
        ppo_time = time.perf_counter() - ppo_start
        ppo_info["invoked"] = True
        logger.log("PPO", {**ppo_info, "time_s": ppo_time})

        safety_start = time.perf_counter()
        safety = SafetyLayer(task_data_mb=float(task.get("data_mb", 0.0)))
        if final_node is None:
            fallback = "ppo_unavailable_or_masked"
            final_node = safety.fallback(predicted_nodes, float(task.get("deadline_ms", 1000.0)) / 1000.0, lambda node: _edge_latency(task, node))
        if final_node is None:
            fallback = "no_safe_edge_node"
            final_tier = "cloud" if state.get("cloud", [{}])[0].get("availability", False) else "infeasible"
        safety_time = time.perf_counter() - safety_start
        logger.log("Safety", {"candidate": final_node, "fallback": fallback, "time_s": safety_time})
    elif final_tier == "local":
        final_node = state.get("local")
    elif final_tier == "cloud":
        final_node = (state.get("cloud") or [None])[0]

    execution_mode = str(config.get("execution_mode", "simulation")) if isinstance(config, dict) else "simulation"
    if final_tier == "infeasible":
        execution = {"mode": execution_mode, "tier": "infeasible", "feasible": False}
    else:
        execution = execute_task(final_tier, final_node, task, execution_mode)
    logger.log("Execution", {"result": execution})

    decision_overhead = {
        "T_read": metrics_time,
        "T_metrics": metrics_time,
        "T_GRU": gru_time,
        "T_GAT": gat_time,
        "T_MILP": milp_time,
        "T_PPO": ppo_time if ppo_info.get("invoked") else 0.0,
        "T_safety": safety_time,
        "T_commit": 0.0,
    }
    decision_overhead["total"] = sum(decision_overhead.values())
    record = {
        "task_id": task.get("task_id", f"reu-{time.time_ns()}"),
        "arrival_time": arrival_time,
        "decision_timestamp": time.time(),
        "task_size": task.get("data_mb"),
        "task_compute": task.get("task_flops"),
        "deadline": task.get("deadline_ms"),
        "local_state": state.get("local"),
        "edge_states": [
            {key: value for key, value in node.items() if key != "history"}
            for node in state.get("edge", [])
        ],
        "cloud_state": state.get("cloud"),
        "ran_state": state.get("ran"),
        "gru_prediction": predictions,
        "gat_suitability": suitability.tolist(),
        "milp_tier_decision": tier_decision["tier_decision"],
        "milp_y": tier_decision.get("y", {}),
        "milp_costs": tier_decision.get("costs", {}),
        "feasible_edge_nodes": tier_decision.get("feasible_edge_nodes", []),
        "ppo_invoked": bool(ppo_info.get("invoked", False)),
        "ppo_action": final_node if final_tier == "edge" else None,
        "safety_result": fallback is None,
        "fallback": fallback,
        "final_tier": final_tier,
        "final_edge_node": final_node if final_tier == "edge" else None,
        "prediction_timestamp": state.get("collected_at"),
        "cache_age_s": cache.age_s() if cache else None,
        "execution_mode": execution.get("mode"),
        "execution_start": execution.get("execution_start"),
        "execution_finish": execution.get("execution_finish"),
        "latency": execution.get("latency_s"),
        "deadline_met": bool(
            execution.get("feasible", False)
            and execution.get("latency_s", float("inf")) <= task.get("deadline_ms", 1000.0) / 1000.0
        ),
        "decision_overhead": decision_overhead,
        "refresh_overhead": dict(snapshot.refresh_overhead),
        "decision_log": logger.summary()["entries"],
        "result": execution,
    }
    logger.log("Feedback", {
        "task_id": record["task_id"],
        "final_tier": final_tier,
        "latency_s": execution.get("latency_s"),
        "deadline_met": execution.get("feasible", False),
    })
    record["decision_log"] = logger.summary()["entries"]
    DEBUG_LAST["reu_record"] = record
    DEBUG_LAST["logger"] = logger.summary()
    return record


if __name__ == "__main__":
    print(json.dumps(process_reu_task(build_task()), indent=2, default=str))
