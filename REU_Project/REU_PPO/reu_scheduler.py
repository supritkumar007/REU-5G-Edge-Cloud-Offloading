from __future__ import annotations

import os
import sys
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

REU_GRU_GAT_MILP_DIR = Path(__file__).resolve().parents[1] / "REU_GRU_GAT_MILP"
PROJECT_ROOT = REU_GRU_GAT_MILP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(REU_GRU_GAT_MILP_DIR) not in sys.path:
    sys.path.insert(0, str(REU_GRU_GAT_MILP_DIR))

from reu_decision_core import UnifiedMonitor, build_task, process_reu_task, refresh_prediction_cache  # noqa: E402
from monitoring.monitor import load_testbed_config  # noqa: E402
from prediction.gru_model import GRUInference  # noqa: E402
from prediction.cache import PredictionCache  # noqa: E402
from scheduling.ppo_scheduler import PPOEdgeScheduler  # noqa: E402
from topology.gat_model import GATInference  # noqa: E402
from topology.topology_builder import build_adjacency  # noqa: E402

BACKEND_URLS = os.getenv(
    "BACKEND_URLS",
    "http://172.16.23.129:30081,http://172.16.23.129:30082,http://172.16.23.129:30083,http://172.16.23.129:30085,http://172.16.23.129:30086,http://172.16.23.129:30087,http://172.16.23.129:30088,http://172.16.23.129:30089,http://172.16.23.129:30090,http://172.16.23.129:30091",
).split(",")
BACKEND_URLS = [b.strip() for b in BACKEND_URLS if b.strip()]
EDGE_SERVICES = [(f"edge{index}", url) for index, url in enumerate(BACKEND_URLS, start=1)]

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.state.last_decision = None
prediction_cache = PredictionCache(refresh_interval_s=5.0)
logger = logging.getLogger("reu-scheduler")


def _refresh_worker() -> None:
    monitor = UnifiedMonitor(edge_services=EDGE_SERVICES)
    while True:
        if prediction_cache.is_stale():
            try:
                refresh_prediction_cache(monitor, prediction_cache)
            except Exception:
                logger.exception("REU state/model refresh failed; task-time refresh remains available")
        time.sleep(1.0)


@app.on_event("startup")
def startup() -> None:
    threading.Thread(target=_refresh_worker, daemon=True, name="reu-state-refresh").start()


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    task = build_task(data_mb=max(1e-3, len(raw) / (1024 * 1024)), task_flops=1.2e9, deadline_ms=1000.0)
    task["payload"] = raw
    task["filename"] = file.filename or "task.bin"
    result = process_reu_task(task, monitor=UnifiedMonitor(edge_services=EDGE_SERVICES), cache=prediction_cache)
    app.state.last_decision = result
    execution = result.get("result", {})
    storage = execution.get("storage", {})
    return {
        "scheduler": "REU",
        "task_id": result.get("task_id"),
        "final_tier": result["final_tier"],
        "final_edge_node": result["final_edge_node"],
        "classification": execution.get("classification"),
        "latency_ms": (execution.get("latency_s") or 0.0) * 1000.0,
        "end_to_end_latency_ms": (
            (result.get("decision_overhead", {}).get("total", 0.0) + execution.get("latency_s", 0.0) + (storage.get("upload_latency_s") or 0.0)) * 1000.0
        ),
        "storage_status": storage.get("storage_status"),
        "storage_id": storage.get("storage_id"),
        "storage_upload_latency_ms": (storage.get("upload_latency_s") or 0.0) * 1000.0,
        "decision_overhead_ms": result.get("decision_overhead", {}).get("total", 0.0) * 1000.0,
        "decision": result,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    snapshot = prediction_cache.get()
    cached_state = snapshot.state if snapshot is not None else None
    return {
        "status": "REU scheduler running",
        "backend_count": len(BACKEND_URLS),
        "edge_available": sum(bool(node.get("availability")) for node in cached_state["edge"]) if cached_state else None,
        "cloud_available": bool(cached_state["cloud"][0].get("availability")) if cached_state else None,
        "ran_available": bool(cached_state.get("ran", {}).get("available")) if cached_state else None,
        "gnb_count": cached_state.get("ran", {}).get("gnb_count") if cached_state else None,
        "ran_ue_count": cached_state.get("ran", {}).get("ran_ue_count") if cached_state else None,
        "amf_session_count": cached_state.get("ran", {}).get("amf_session_count") if cached_state else None,
        "state_age_s": prediction_cache.age_s(),
        "policy": "PPO_edge_only",
    }


@app.get("/state")
def state() -> Dict[str, Any]:
    return UnifiedMonitor(edge_services=EDGE_SERVICES).collect()


@app.get("/models")
def models() -> Dict[str, Any]:
    config = load_testbed_config()
    paths = config.get("model_paths", {})
    return {
        "gru": GRUInference(PROJECT_ROOT / paths.get("gru", "models/gru/gru_checkpoint.pt")).status,
        "gat": GATInference(PROJECT_ROOT / paths.get("gat", "models/gat/gat_checkpoint.pt")).status,
        "ppo": PPOEdgeScheduler(PROJECT_ROOT / paths.get("ppo", "models/ppo/ppo_policy.zip")).status,
    }


@app.get("/decision")
def decision() -> Dict[str, Any]:
    return app.state.last_decision or {"status": "no_decision"}


if __name__ == "__main__":
    uvicorn.run("reu_scheduler:app", host="0.0.0.0", port=5001)

