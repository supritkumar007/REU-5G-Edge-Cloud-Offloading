from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image

from execution.cloud_storage import CloudStorageClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOCAL_LABELS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
LOCAL_MODEL_PATH = PROJECT_ROOT / "models" / "local" / "local_classifier.pt"


class _LocalCNN(nn.Module):
    """Simple CNN for local image classification (CIFAR-10 style, 32x32x3 input)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class LocalImageClassifier:
    """Checkpoint-backed local image classifier using a trained PyTorch CNN."""

    def __init__(self, checkpoint: Optional[Path] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint) if checkpoint else LOCAL_MODEL_PATH
        self.model: Optional[_LocalCNN] = None
        self.status = "not_loaded"
        self.classes = LOCAL_LABELS
        if self.checkpoint.exists():
            try:
                self.model = _LocalCNN(num_classes=len(self.classes)).to(self.device)
                checkpoint_data = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
                state_dict = checkpoint_data.get("state_dict", checkpoint_data) if isinstance(checkpoint_data, dict) else checkpoint_data
                self.model.load_state_dict(state_dict)
                if isinstance(checkpoint_data, dict) and "classes" in checkpoint_data:
                    self.classes = checkpoint_data["classes"]
                self.model.eval()
                self.status = "checkpoint_loaded"
            except (ImportError, RuntimeError, ValueError, OSError, KeyError) as exc:
                self.status = f"checkpoint_load_failed:{type(exc).__name__}"
        else:
            self.status = "checkpoint_missing"

    def classify(self, image_bytes: bytes) -> Dict[str, Any]:
        started = time.perf_counter()
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image = image.resize((32, 32))
            tensor = (
                torch.tensor(np.asarray(image, dtype=np.float32) / 255.0, dtype=torch.float32)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
            if self.model is None:
                finished = time.perf_counter()
                return {
                    "class": "unclassified",
                    "confidence": 0.0,
                    "inference_ms": (finished - started) * 1000.0,
                    "model": "local_classifier_unavailable",
                    "feasible": False,
                    "error": "local_classifier_not_loaded",
                }
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                index = int(torch.argmax(probs).item())
                confidence = float(probs[index].item())
            finished = time.perf_counter()
            return {
                "class": self.classes[index] if index < len(self.classes) else f"class_{index}",
                "confidence": confidence,
                "inference_ms": (finished - started) * 1000.0,
                "model": "local_cnn",
                "feasible": True,
            }
        except Exception as exc:
            finished = time.perf_counter()
            return {
                "class": "error",
                "confidence": 0.0,
                "inference_ms": (finished - started) * 1000.0,
                "model": "local_cnn",
                "feasible": False,
                "error": type(exc).__name__,
            }


_local_classifier: Optional[LocalImageClassifier] = None


def get_local_classifier() -> LocalImageClassifier:
    global _local_classifier
    if _local_classifier is None:
        _local_classifier = LocalImageClassifier()
    return _local_classifier


def _result(tier: str, mode: str, started: float, finished: float, **extra: Any) -> Dict[str, Any]:
    return {
        "tier": tier,
        "mode": mode,
        "execution_start": started,
        "execution_finish": finished,
        "latency_s": finished - started,
        **extra,
    }


def execute_local(task: Dict[str, Any], mode: str) -> Dict[str, Any]:
    started = time.time()
    payload = task.get("payload", b"")
    digest = hashlib.sha256(payload if isinstance(payload, bytes) else str(payload).encode()).hexdigest()
    classifier = get_local_classifier()
    classification = classifier.classify(payload)
    finished = time.time()
    return _result(
        "local",
        mode,
        started,
        finished,
        feasible=classification.get("feasible", False),
        digest=digest,
        endpoint="local",
        classification=classification,
    )


def execute_remote(tier: str, node: Dict[str, Any], task: Dict[str, Any], mode: str, timeout: float = 30.0) -> Dict[str, Any]:
    started = time.time()
    base_url = str(node.get("base_url", "")).rstrip("/")
    predict_path = str(node.get("predict_path", "/predict"))
    if not base_url:
        return _result(tier, mode, started, time.time(), feasible=False, error="missing_base_url")
    if not predict_path.startswith("/"):
        predict_path = f"/{predict_path}"
    endpoint = f"{base_url}{predict_path}"
    try:
        response = requests.post(
            endpoint,
            files={"file": (task.get("filename", "task.bin"), task.get("payload", b""))},
            timeout=timeout,
        )
        finished = time.time()
        try:
            body: Any = response.json()
        except ValueError:
            body = response.text
        return _result(
            tier,
            mode,
            started,
            finished,
            feasible=response.ok,
            status_code=response.status_code,
            response=body,
            endpoint=endpoint,
            classification=body if isinstance(body, dict) else None,
        )
    except requests.RequestException as exc:
        return _result(tier, mode, started, time.time(), feasible=False, error=type(exc).__name__, endpoint=endpoint)


def upload_to_cloud_storage(
    image_bytes: bytes,
    filename: str,
    task_id: str,
    tier: str,
    edge_node: Optional[str] = None,
    classification_result: Optional[Dict[str, Any]] = None,
    execution_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Upload the original image to Cloud5 storage. Idempotent via stable task ID."""
    client = CloudStorageClient()
    return client.upload(
        image_bytes=image_bytes,
        filename=filename,
        task_id=task_id,
        tier=tier,
        edge_node=edge_node,
        classification_result=classification_result,
        execution_metrics=execution_metrics,
    )


def execute_task(
    tier: str,
    node: Optional[Dict[str, Any]],
    task: Dict[str, Any],
    mode: str = "simulation",
    timeout: float = 30.0,
    upload_storage: bool = True,
) -> Dict[str, Any]:
    if tier == "local":
        execution = execute_local(task, mode)
    elif mode != "testbed":
        started = time.time()
        simulated_latency = 0.18 + float(task.get("data_mb", 1.0)) * (0.05 if tier == "edge" else 0.07)
        finished = started + simulated_latency
        execution = _result(tier, mode, started, finished, feasible=True, node=(node or {}).get("id"))
    elif node is None:
        return _result(tier, mode, time.time(), time.time(), feasible=False, error="missing_execution_node")
    else:
        execution = execute_remote(tier, node, task, mode, timeout)

    payload = task.get("payload", b"")
    filename = task.get("filename", "task.bin")
    task_id = task.get("task_id", f"task-{int(time.time()*1000)}")
    edge_node_id = (node or {}).get("id") if tier == "edge" else None

    classification_result = None
    if isinstance(execution.get("classification"), dict):
        classification_result = execution["classification"]
    elif isinstance(execution.get("response"), dict):
        classification_result = execution["response"]

    execution_metrics = {
        "execution_latency_s": execution.get("latency_s"),
        "tier": tier,
        "edge_node": edge_node_id,
        "feasible": execution.get("feasible"),
    }

    if upload_storage and mode == "testbed":
        storage_start = time.time()
        storage_result = upload_to_cloud_storage(
            image_bytes=payload if isinstance(payload, bytes) else str(payload).encode(),
            filename=filename,
            task_id=task_id,
            tier=tier,
            edge_node=edge_node_id,
            classification_result=classification_result,
            execution_metrics=execution_metrics,
        )
        storage_latency = time.time() - storage_start
        execution["storage"] = storage_result
        execution["storage_upload_latency_s"] = storage_latency
        if storage_result.get("storage_status") != "success":
            execution["storage_failed"] = True
            execution["storage_error"] = storage_result.get("error")
        else:
            execution["storage_id"] = storage_result.get("storage_id")
    elif upload_storage:
        execution["storage"] = {
            "storage_status": "skipped",
            "reason": f"storage upload skipped in {mode} mode",
            "task_id": task_id,
        }
        execution["storage_upload_latency_s"] = 0.0

    return execution
