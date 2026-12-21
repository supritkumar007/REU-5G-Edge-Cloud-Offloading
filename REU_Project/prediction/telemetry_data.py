from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

FEATURE_NAMES = (
    "utilization",
    "memory_utilization",
    "queue",
    "bandwidth_mbps",
    "resource_state",
    "workload_state",
)


def _fetch(url: str, timeout: float) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    started = time.perf_counter()
    try:
        response = requests.get(url, timeout=timeout)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.raise_for_status()
        return response.json(), elapsed_ms
    except (requests.RequestException, ValueError):
        return None, None


def collect_training_corpus(config: Dict[str, Any], timeout: float = 3.0) -> Dict[str, Any]:
    """Export retained per-service telemetry without synthesizing measurements."""
    collected_at = time.time()
    nodes: List[Dict[str, Any]] = []
    for node_config in config.get("edge", []):
        node_id = str(node_config["id"])
        base_url = str(node_config["base_url"]).rstrip("/")
        metrics, probe_rtt_ms = _fetch(f"{base_url}/metrics", timeout)
        status, _ = _fetch(f"{base_url}/status", timeout)
        if not metrics or not isinstance(metrics.get("instances"), list):
            nodes.append({"id": node_id, "base_url": base_url, "available": False, "samples": []})
            continue

        samples: List[Dict[str, Any]] = []
        previous: Optional[Dict[str, Any]] = None
        for item in metrics["instances"]:
            timestamp = float(item.get("timestamp", collected_at))
            cpu = item.get("cpu_percent")
            memory = item.get("memory_percent")
            active = item.get("current_requests")
            queue = item.get("queue_length", item.get("queue", active))
            sent = item.get("net_bytes_sent")
            received = item.get("net_bytes_recv")
            bandwidth = None
            if previous is not None and timestamp > previous["timestamp"]:
                old_bytes = previous.get("net_bytes_sent"), previous.get("net_bytes_recv")
                if sent is not None and received is not None and all(value is not None for value in old_bytes):
                    delta_bytes = max(0.0, float(sent) - float(old_bytes[0])) + max(0.0, float(received) - float(old_bytes[1]))
                    bandwidth = delta_bytes * 8.0 / (timestamp - previous["timestamp"]) / 1e6
            cpu_fraction = float(cpu) / 100.0 if cpu is not None else None
            memory_fraction = float(memory) / 100.0 if memory is not None else None
            resource_values = [value for value in (cpu_fraction, memory_fraction) if value is not None]
            samples.append({
                "timestamp": timestamp,
                "utilization": cpu_fraction,
                "memory_utilization": memory_fraction,
                "queue": float(queue) if queue is not None else None,
                "bandwidth_mbps": bandwidth,
                "resource_state": float(np.mean(resource_values)) if resource_values else None,
                "workload_state": float(active) if active is not None else None,
                "active_requests": int(active) if active is not None else None,
                "rtt_probe_ms": probe_rtt_ms,
                "sources": {
                    "utilization": "measured:edge_metrics",
                    "memory_utilization": "measured:edge_metrics" if memory is not None else "unavailable",
                    "queue": "measured:edge_metrics" if item.get("queue_length", item.get("queue")) is not None else "estimated:active_requests",
                    "bandwidth_mbps": "estimated:network_byte_counter_delta" if bandwidth is not None else "unavailable:first_counter_sample",
                    "resource_state": "derived:mean_cpu_memory",
                    "workload_state": "measured:edge_metrics" if active is not None else "unavailable",
                    "rtt_probe_ms": "measured:metrics_http_request" if probe_rtt_ms is not None else "unavailable",
                },
            })
            previous = {"timestamp": timestamp, "net_bytes_sent": sent, "net_bytes_recv": received}

        nodes.append({
            "id": node_id,
            "base_url": base_url,
            "available": True,
            "status": status,
            "current_probe_rtt_ms": probe_rtt_ms,
            "samples": samples,
        })

    return {
        "schema_version": 1,
        "collected_at": collected_at,
        "data_source": "live_edge_metrics_endpoints",
        "feature_names": list(FEATURE_NAMES),
        "nodes": nodes,
    }


def save_corpus(corpus: Dict[str, Any], output: Path | str) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    return path


def load_gru_windows(corpus: Dict[str, Any], window: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    sequences: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    target_times: List[float] = []
    node_ids: List[str] = []
    for node in corpus.get("nodes", []):
        valid = []
        for sample in node.get("samples", []):
            values = [sample.get(name) for name in FEATURE_NAMES]
            if all(value is not None and np.isfinite(float(value)) for value in values):
                valid.append((float(sample["timestamp"]), np.asarray(values, dtype=np.float32)))
        valid.sort(key=lambda value: value[0])
        for target_index in range(window, len(valid)):
            sequences.append(np.stack([entry[1] for entry in valid[target_index - window:target_index]]))
            targets.append(valid[target_index][1])
            target_times.append(valid[target_index][0])
            node_ids.append(str(node["id"]))
    if not sequences:
        raise ValueError(f"No complete GRU windows found; need at least {window + 1} complete samples per Edge node")
    return (
        np.stack(sequences),
        np.stack(targets),
        np.asarray(target_times, dtype=np.float64),
        node_ids,
    )


def chronological_masks(target_times: Sequence[float], train_fraction: float = 0.7, validation_fraction: float = 0.15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.asarray(target_times, dtype=np.float64)
    if len(times) < 10:
        raise ValueError("At least 10 chronological target samples are required for train/validation/test splits")
    train_cut = float(np.quantile(times, train_fraction))
    validation_cut = float(np.quantile(times, train_fraction + validation_fraction))
    train = times <= train_cut
    validation = (times > train_cut) & (times <= validation_cut)
    test = times > validation_cut
    if min(train.sum(), validation.sum(), test.sum()) == 0:
        raise ValueError("Chronological split produced an empty partition")
    return train, validation, test
