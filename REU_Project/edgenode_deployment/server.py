from __future__ import annotations

import os
import logging
import threading
import time
from collections import deque
from io import BytesIO
from typing import Any, Dict

import numpy as np
import psutil
import requests
import tensorflow as tf
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_PATH = os.getenv("MODEL_PATH", "/app/cnn_model_converted.h5")
REMOTE_SERVER_URL = os.getenv("REMOTE_SERVER_URL", "http://172.16.23.128:8080/data")
FORWARD_TO_CLOUD = os.getenv("FORWARD_TO_CLOUD", "false").lower() == "true"

LABELS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MODEL_METADATA = {
    "model_name": "reu-edge-cnn-classifier",
    "task_flops": 120000000,
    "input_size": [32, 32, 3],
    "application": "image_classification",
    "deadline_ms": 1000,
}

model = tf.keras.models.load_model(MODEL_PATH)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("reu-edge-inference")
app = FastAPI(title="REU Edge Inference Service")
current_requests = 0
state_lock = threading.Lock()
metrics_lock = threading.Lock()
metrics_window = deque(maxlen=60)


def _sample_metrics() -> Dict[str, Any]:
    process = psutil.Process()
    network = psutil.net_io_counters()
    with state_lock:
        active = current_requests
    return {
        "timestamp": time.time(),
        "current_requests": active,
        "queue_length": active,
        "queue": float(active),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory_percent": psutil.virtual_memory().percent,
        "process_memory_percent": process.memory_percent(),
        "net_bytes_sent": network.bytes_sent,
        "net_bytes_recv": network.bytes_recv,
        "num_threads": process.num_threads(),
    }


def _capture_metrics() -> None:
    while True:
        sample = _sample_metrics()
        with metrics_lock:
            metrics_window.append(sample)
        time.sleep(1.0)


@app.on_event("startup")
def startup() -> None:
    threading.Thread(target=_capture_metrics, daemon=True, name="metrics-collector").start()


def _forward_to_cloud(image_bytes: bytes, filename: str, content_type: str) -> None:
    try:
        response = requests.post(
            REMOTE_SERVER_URL,
            files={"file": (filename, image_bytes, content_type)},
            timeout=10.0,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Cloud forwarding failed: %s", type(exc).__name__)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/status")
def status() -> Dict[str, Any]:
    snapshot = _sample_metrics()
    snapshot.update({
        "task": min(snapshot["current_requests"] / 10.0, 1.0),
        "model_flops": MODEL_METADATA["task_flops"],
        "deadline_ms": MODEL_METADATA["deadline_ms"],
    })
    return snapshot


@app.get("/model_info")
def model_info() -> Dict[str, Any]:
    return MODEL_METADATA


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    with metrics_lock:
        snapshots = list(metrics_window)
    if not snapshots:
        snapshots = [_sample_metrics()]
    return {"instances": snapshots}


@app.post("/predict")
async def predict(file: UploadFile = File(...), background_tasks: BackgroundTasks = None) -> Dict[str, Any]:
    global current_requests
    with state_lock:
        current_requests += 1
    started = time.perf_counter()
    try:
        image_bytes = await file.read()
        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB").resize((32, 32))
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a supported image") from exc
        tensor = np.expand_dims(np.asarray(image, dtype=np.float32) / 255.0, axis=0)
        scores = model.predict(tensor, verbose=0)[0]
        index = int(np.argmax(scores))
        result = {
            "class": LABELS[index],
            "confidence": float(scores[index]),
            "inference_ms": (time.perf_counter() - started) * 1000.0,
            "current_requests": current_requests,
            "model": MODEL_METADATA["model_name"],
        }
        if FORWARD_TO_CLOUD and background_tasks is not None:
            background_tasks.add_task(
                _forward_to_cloud,
                image_bytes,
                file.filename or "task.jpg",
                file.content_type or "application/octet-stream",
            )
        return result
    finally:
        with state_lock:
            current_requests -= 1
