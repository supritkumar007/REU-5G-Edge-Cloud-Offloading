from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable

import requests

from monitoring.monitor import UnifiedMonitor, load_testbed_config


def probe(config: Dict[str, Any]) -> Dict[str, Any]:
    timeout = float(config.get("timeouts", {}).get("metrics_seconds", 2.0))
    result: Dict[str, Any] = {"timestamp": time.time(), "edge": [], "cloud": {}}
    for node in config.get("edge", []):
        base_url = str(node["base_url"]).rstrip("/")
        entry = {"id": node["id"], "base_url": base_url}
        for path in ("/health", "/metrics"):
            started = time.perf_counter()
            try:
                response = requests.get(base_url + path, timeout=timeout)
                entry[path] = {"status_code": response.status_code, "rtt_ms": (time.perf_counter() - started) * 1000.0}
            except requests.RequestException as exc:
                entry[path] = {"status_code": None, "error": type(exc).__name__, "rtt_ms": (time.perf_counter() - started) * 1000.0}
        result["edge"].append(entry)
    cloud = config.get("cloud", {})
    base_url = str(cloud.get("base_url", "")).rstrip("/")
    try:
        response = requests.get(base_url + str(cloud.get("metrics_path", "/metrics")), timeout=timeout)
        result["cloud"] = {"status_code": response.status_code, "base_url": base_url}
    except requests.RequestException as exc:
        result["cloud"] = {"status_code": None, "base_url": base_url, "error": type(exc).__name__}
    return result


if __name__ == "__main__":
    output = probe(load_testbed_config())
    output_path = Path("evaluation/connectivity_latest.json")
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
