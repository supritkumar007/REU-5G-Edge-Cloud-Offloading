from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from monitoring.monitor import load_testbed_config
from prediction.telemetry_data import save_corpus

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fetch_json(url: str, timeout: float) -> Optional[Dict[str, Any]]:
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def collect_extended_telemetry(
    config: Dict[str, Any],
    duration_s: float = 300.0,
    interval_s: float = 5.0,
    output: Path = PROJECT_ROOT / "data" / "telemetry" / "extended_edge_history.json",
) -> Dict[str, Any]:
    """Collect Edge telemetry over an extended duration with load variation.

    Runs for ``duration_s`` seconds, polling every ``interval_s`` seconds.
    This produces longer, more varied telemetry windows for GRU training
    than a single-point snapshot collection.
    """
    end_time = time.time() + duration_s
    nodes: Dict[str, Dict[str, Any]] = {}

    for node_config in config.get("edge", []):
        node_id = str(node_config["id"])
        base_url = str(node_config["base_url"]).rstrip("/")
        nodes[node_id] = {
            "id": node_id,
            "base_url": base_url,
            "samples": [],
            "available": False,
        }

    sample_index = 0
    while time.time() < end_time:
        collected_at = time.time()
        for node_config in config.get("edge", []):
            node_id = str(node_config["id"])
            base_url = str(node_config["base_url"]).rstrip("/")

            metrics = _fetch_json(f"{base_url}/metrics", 3.0)
            status = _fetch_json(f"{base_url}/status", 3.0)

            if not metrics or not isinstance(metrics.get("instances"), list):
                nodes[node_id]["available"] = False
                continue

            nodes[node_id]["available"] = True
            instance = metrics["instances"][-1] if metrics["instances"] else {}
            cpu = instance.get("cpu_percent")
            memory = instance.get("memory_percent")
            active = instance.get("current_requests")
            queue = instance.get("queue_length", instance.get("queue", active))
            sent = instance.get("net_bytes_sent")
            received = instance.get("net_bytes_recv")

            cpu_fraction = float(cpu) / 100.0 if cpu is not None else None
            memory_fraction = float(memory) / 100.0 if memory is not None else None
            resource_values = [v for v in (cpu_fraction, memory_fraction) if v is not None]
            compute_capacity = instance.get("compute_capacity", instance.get("cpu_cores", 1.0))

            nodes[node_id]["samples"].append({
                "timestamp": collected_at,
                "sample_index": sample_index,
                "utilization": cpu_fraction,
                "memory_utilization": memory_fraction,
                "queue": float(queue) if queue is not None else None,
                "bandwidth_mbps": None,
                "resource_state": float(sum(resource_values) / len(resource_values)) if resource_values else None,
                "workload_state": float(active) if active is not None else None,
                "active_requests": int(active) if active is not None else None,
                "rtt_probe_ms": None,
                "compute_capacity": float(compute_capacity) if compute_capacity is not None else None,
                "status": status,
                "sources": {
                    "utilization": "measured:edge_metrics",
                    "memory_utilization": "measured:edge_metrics",
                    "queue": "measured:edge_metrics",
                    "bandwidth_mbps": "unavailable",
                    "resource_state": "derived:mean_cpu_memory",
                    "workload_state": "measured:edge_metrics",
                    "compute_capacity": "measured:edge_metrics",
                },
            })
        sample_index += 1

        # Sleep until next interval
        next_tick = collected_at + interval_s
        sleep_for = max(0.1, next_tick - time.time())
        time.sleep(sleep_for)

    corpus = {
        "schema_version": 2,
        "collected_at": time.time(),
        "duration_s": duration_s,
        "interval_s": interval_s,
        "total_samples_per_node": sample_index,
        "data_source": "extended_live_edge_metrics",
        "feature_names": [
            "utilization",
            "memory_utilization",
            "queue",
            "bandwidth_mbps",
            "resource_state",
            "workload_state",
        ],
        "nodes": list(nodes.values()),
    }

    saved_path = save_corpus(corpus, output)
    return {"saved": str(saved_path), "nodes": {nid: len(ndata["samples"]) for nid, ndata in nodes.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect extended Edge telemetry for GRU training with load variation.")
    parser.add_argument("--duration", type=float, default=300.0, help="Collection duration in seconds (default 300s)")
    parser.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds (default 5s)")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "telemetry" / "extended_edge_history.json")
    args = parser.parse_args()

    config = load_testbed_config()
    result = collect_extended_telemetry(config, duration_s=args.duration, interval_s=args.interval, output=args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
