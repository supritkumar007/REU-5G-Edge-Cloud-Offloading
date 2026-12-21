from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psutil
import numpy as np
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "testbed.yaml"


def load_testbed_config(path: Optional[Path] = None) -> Dict[str, Any]:
    config_path = path or Path(os.getenv("REU_TESTBED_CONFIG", DEFAULT_CONFIG))
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if os.getenv("REU_EXECUTION_MODE"):
        config["execution_mode"] = os.environ["REU_EXECUTION_MODE"]
    return config


def _metric(value: Any, source: str) -> Dict[str, Any]:
    return {"value": value, "source": source}


class UnifiedMonitor:
    """Collect measured CoreEdge, Edge, and Cloud state without hiding gaps."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        edge_services: Optional[Sequence[Tuple[str, str]]] = None,
        timeout: Optional[float] = None,
    ):
        self.config = config or load_testbed_config()
        configured_edges = [
            (str(item["id"]), str(item["base_url"]))
            for item in self.config.get("edge", [])
        ]
        self.edge_services = list(edge_services or configured_edges)
        self.configured_edge_by_id = {str(item["id"]): item for item in self.config.get("edge", [])}
        calibration_path = PROJECT_ROOT / self.config.get("edge_latency_calibration", "config/edge_latency_calibration.yaml")
        try:
            calibration_config = yaml.safe_load(calibration_path.read_text(encoding="utf-8")) or {}
        except OSError:
            calibration_config = {}
        self.edge_calibration = calibration_config.get("edge", {})
        self.edge_calibration_metadata = {
            key: value for key, value in calibration_config.items() if key != "edge"
        }
        self.timeout = float(timeout or self.config.get("timeouts", {}).get("metrics_seconds", 2.0))
        cloud = self.config.get("cloud", {})
        self.cloud = {
            "id": cloud.get("id", "cloud5"),
            "base_url": cloud.get("base_url", ""),
            "metrics_path": cloud.get("metrics_path", "/metrics"),
            "status_path": cloud.get("status_path", "/status"),
            "predict_path": cloud.get("predict_path", "/predict"),
            "calibrated_inference_latency_ms": cloud.get("calibrated_inference_latency_ms"),
            "calibration_payload_mb": cloud.get("calibration_payload_mb", 0.0),
            "calibration_source": cloud.get("calibration_source"),
        }
        self.ran = self.config.get("ran", {})

    def _get_json(self, url: str) -> Tuple[Dict[str, Any], Optional[float], Optional[str]]:
        started = time.perf_counter()
        try:
            response = requests.get(url, timeout=self.timeout)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if response.status_code != 200:
                return {}, elapsed_ms, f"http_{response.status_code}"
            return response.json(), elapsed_ms, None
        except requests.RequestException as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return {}, elapsed_ms, type(exc).__name__
        except ValueError:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return {}, elapsed_ms, "invalid_json"

    @staticmethod
    def _latest_instance(metrics: Dict[str, Any]) -> Dict[str, Any]:
        instances = metrics.get("instances")
        if isinstance(instances, list) and instances:
            return instances[-1] if isinstance(instances[-1], dict) else {}
        return metrics

    @staticmethod
    def _history(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        instances = metrics.get("instances")
        if not isinstance(instances, list):
            return []
        history: List[Dict[str, Any]] = []
        previous: Optional[Dict[str, Any]] = None
        for item in instances:
            if not isinstance(item, dict):
                continue
            timestamp = float(item.get("timestamp", 0.0))
            cpu = item.get("cpu_percent")
            memory = item.get("memory_percent")
            active = item.get("current_requests")
            queue = item.get("queue_length", item.get("queue", active))
            bandwidth = None
            if previous and timestamp > previous["timestamp"]:
                if all(item.get(key) is not None for key in ("net_bytes_sent", "net_bytes_recv")) and all(previous.get(key) is not None for key in ("net_bytes_sent", "net_bytes_recv")):
                    delta = max(0.0, float(item["net_bytes_sent"]) - float(previous["net_bytes_sent"]))
                    delta += max(0.0, float(item["net_bytes_recv"]) - float(previous["net_bytes_recv"]))
                    bandwidth = delta * 8.0 / (timestamp - previous["timestamp"]) / 1e6
            cpu_fraction = float(cpu) / 100.0 if cpu is not None else None
            memory_fraction = float(memory) / 100.0 if memory is not None else None
            resource_values = [value for value in (cpu_fraction, memory_fraction) if value is not None]
            history.append({
                "timestamp": timestamp,
                "utilization": cpu_fraction,
                "memory_utilization": memory_fraction,
                "queue": float(queue) if queue is not None else 0.0,
                "bandwidth_mbps": bandwidth,
                "resource_state": float(np.mean(resource_values)) if resource_values else 0.0,
                "workload_state": float(active) if active is not None else 0.0,
                "active_requests": int(active) if active is not None else 0,
            })
            previous = item
        return history

    def local_state(self) -> Dict[str, Any]:
        cpu = psutil.cpu_percent(interval=0.05) / 100.0
        memory = psutil.virtual_memory().percent / 100.0
        return {
            "id": "local",
            "utilization": cpu,
            "memory_utilization": memory,
            "queue": 0.0,
            "compute_capacity": float(psutil.cpu_count(logical=True) or 1),
            "bandwidth_mbps": None,
            "rtt_ms": None,
            "workload_state": cpu,
            "availability": True,
            "metric_sources": {
                "utilization": _metric(cpu, "measured:psutil"),
                "memory_utilization": _metric(memory, "measured:psutil"),
                "queue": _metric(0.0, "unavailable:local_queue"),
                "compute_capacity": _metric(float(psutil.cpu_count(logical=True) or 1), "measured:logical_cpu_count"),
                "bandwidth_mbps": _metric(None, "unavailable:local_bandwidth"),
                "rtt_ms": _metric(None, "unavailable:local_rtt"),
            },
        }

    def edge_state(self) -> List[Dict[str, Any]]:
        nodes: List[Dict[str, Any]] = []
        for node_id, base_url in self.edge_services:
            metrics, rtt_ms, error = self._get_json(f"{base_url}/metrics")
            instance = self._latest_instance(metrics)
            available = not error and bool(metrics)
            cpu = instance.get("cpu_percent")
            memory = instance.get("memory_percent")
            active = instance.get("current_requests")
            queue = metrics.get("queue")
            bandwidth = metrics.get("bandwidth_mbps")
            calibration = self.edge_calibration.get(node_id, {})
            if queue is None:
                queue = float(active or 0)
                queue_source = "estimated:active_requests"
            else:
                queue_source = "measured:metrics"
            nodes.append({
                "id": node_id,
                "base_url": base_url,
                "utilization": float(cpu) / 100.0 if cpu is not None else 1.0,
                "memory_utilization": float(memory) / 100.0 if memory is not None else None,
                "queue": float(queue),
                "active_requests": int(active or 0),
                "compute_capacity": float(instance.get("compute_capacity", instance.get("cpu_cores", 1.0))),
                "bandwidth_mbps": float(bandwidth) if bandwidth is not None else 0.0,
                "rtt_ms": rtt_ms,
                "resource_state": float(cpu) / 100.0 if cpu is not None else 1.0,
                "capacity": 1.0 if available else 0.0,
                "availability": available,
                "history": self._history(metrics),
                "calibrated_inference_latency_ms": calibration.get("latency_ms"),
                "calibration_payload_mb": float(self.edge_calibration_metadata.get("payload_mb", 0.0)),
                "calibration_source": self.edge_calibration_metadata.get("method"),
                "telemetry_error": error,
                "metric_sources": {
                    "utilization": _metric(cpu, "measured:metrics" if cpu is not None else "unavailable"),
                    "memory_utilization": _metric(memory, "measured:metrics" if memory is not None else "unavailable"),
                    "queue": _metric(queue, queue_source),
                    "active_requests": _metric(active, "measured:metrics" if active is not None else "unavailable"),
                    "bandwidth_mbps": _metric(bandwidth, "measured:metrics" if bandwidth is not None else "unavailable"),
                    "rtt_ms": _metric(rtt_ms, "measured:request_rtt" if rtt_ms is not None else "unavailable"),
                    "availability": _metric(available, "measured:metrics_request"),
                    "compute_capacity": _metric(float(instance.get("compute_capacity", instance.get("cpu_cores", 1.0))), "measured:metrics"),
                },
            })
        return nodes

    def cloud_state(self) -> List[Dict[str, Any]]:
        base_url = self.cloud["base_url"]
        metrics, rtt_ms, error = self._get_json(f"{base_url}{self.cloud['metrics_path']}")
        instance = self._latest_instance(metrics)
        status, status_rtt, status_error = self._get_json(f"{base_url}{self.cloud['status_path']}")
        status = status if not status_error else {}
        available = not error and bool(metrics)
        cpu = instance.get("cpu_percent")
        queue = status.get("queue_length", status.get("queue", instance.get("queue", instance.get("queue_length"))))
        active = status.get("current_requests", instance.get("current_requests"))
        return [{
            "id": self.cloud["id"],
            "base_url": base_url,
            "predict_path": self.cloud["predict_path"],
            "utilization": float(cpu) / 100.0 if cpu is not None else 1.0,
            "memory_utilization": float(instance["memory_percent"]) / 100.0 if instance.get("memory_percent") is not None else None,
            "queue": float(queue) if queue is not None else 0.0,
            "active_requests": int(active) if active is not None else None,
            "compute_capacity": None,
            "bandwidth_mbps": None,
            "calibrated_inference_latency_ms": self.cloud["calibrated_inference_latency_ms"],
            "calibration_payload_mb": float(self.cloud.get("calibration_payload_mb") or 0.0),
            "calibration_source": self.cloud["calibration_source"],
            "rtt_ms": rtt_ms,
            "capacity": 1.0 if available else 0.0,
            "availability": available,
            "telemetry_error": error,
            "metric_sources": {
                "utilization": _metric(cpu, "measured:metrics" if cpu is not None else "unavailable"),
                "queue": _metric(queue, "measured:metrics" if queue is not None else "unavailable"),
                "active_requests": _metric(active, "measured:status" if active is not None else "unavailable"),
                "compute_capacity": _metric(None, "unavailable:cloud_metrics"),
                "bandwidth_mbps": _metric(None, "unavailable:cloud_metrics"),
                "rtt_ms": _metric(rtt_ms, "measured:request_rtt" if rtt_ms is not None else "unavailable"),
                "availability": _metric(available, "measured:metrics_request"),
            },
        }]

    def ran_state(self) -> Dict[str, Any]:
        endpoint = self.ran.get("metrics_url")
        if not endpoint:
            return {
                "id": self.ran.get("id", "ran"),
                "available": False,
                "error": "metrics_endpoint_not_configured",
                "radio_metrics": None,
                "metric_sources": {"radio_metrics": _metric(None, "unavailable:not_exported")},
            }
        started = time.perf_counter()
        try:
            response = requests.get(endpoint, timeout=self.timeout)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            response.raise_for_status()
            from prometheus_client.parser import text_string_to_metric_families

            values: Dict[str, float] = {}
            for family in text_string_to_metric_families(response.text):
                for sample in family.samples:
                    values[sample.name] = float(sample.value)
            return {
                "id": self.ran.get("id", "ran"),
                "endpoint": endpoint,
                "available": True,
                "request_rtt_ms": elapsed_ms,
                "gnb_count": values.get("gnb"),
                "ran_ue_count": values.get("ran_ue"),
                "amf_session_count": values.get("amf_session"),
                "initial_registration_requests": values.get("fivegs_amffunction_rm_reginitreq"),
                "initial_registration_successes": values.get("fivegs_amffunction_rm_reginitsucc"),
                "raw_metrics": values,
                "radio_metrics": None,
                "radio_metrics_source": "unavailable:not_exported_by_supplied_gnb_metrics_config",
                "metric_sources": {
                    "gnb_count": _metric(values.get("gnb"), "measured:open5gs_amf_prometheus"),
                    "ran_ue_count": _metric(values.get("ran_ue"), "measured:open5gs_amf_prometheus"),
                    "amf_session_count": _metric(values.get("amf_session"), "measured:open5gs_amf_prometheus"),
                    "radio_metrics": _metric(None, "unavailable:not_exported_by_supplied_gnb_metrics_config"),
                },
            }
        except (requests.RequestException, ImportError, ValueError) as exc:
            return {
                "id": self.ran.get("id", "ran"),
                "endpoint": endpoint,
                "available": False,
                "error": type(exc).__name__,
                "radio_metrics": None,
                "metric_sources": {"radio_metrics": _metric(None, "unavailable")},
            }

    def collect(self) -> Dict[str, Any]:
        collected_at = time.time()
        return {
            "collected_at": collected_at,
            "local": self.local_state(),
            "edge": self.edge_state(),
            "cloud": self.cloud_state(),
            "ran": self.ran_state(),
        }
