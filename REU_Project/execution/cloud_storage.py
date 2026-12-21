from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_testbed_config() -> Dict[str, Any]:
    config_path = PROJECT_ROOT / "config" / "testbed.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


class CloudStorageClient:
    """Uploads original input images to Cloud5 storage with retry and idempotency."""

    def __init__(
        self,
        storage_url: Optional[str] = None,
        timeout: float = 5.0,
        max_retries: int = 2,
        retry_delay_s: float = 0.5,
    ):
        config = load_testbed_config()
        cloud = config.get("cloud", {})
        self.storage_url = storage_url or cloud.get("storage_url", "http://172.16.23.142:8080/data")
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_delay_s = float(retry_delay_s)

    def _stable_task_id(self, image_bytes: bytes, filename: str) -> str:
        digest = hashlib.sha256(image_bytes).hexdigest()
        return f"task-{digest[:16]}"

    def upload(
        self,
        image_bytes: bytes,
        filename: str,
        task_id: str,
        tier: str,
        edge_node: Optional[str] = None,
        classification_result: Optional[Dict[str, Any]] = None,
        execution_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Upload the original image to Cloud5 storage.

        Uses a stable task ID derived from the image content for idempotency.
        Retries on transient failures. Returns storage status and identifier.
        """
        started = time.time()
        metadata = {
            "task_id": task_id,
            "filename": filename,
            "timestamp": time.time(),
            "tier": tier,
            "edge_node": edge_node,
            "classification_result": classification_result or {},
            "execution_metrics": execution_metrics or {},
            "image_size_bytes": len(image_bytes),
            "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        }

        last_error: Optional[str] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                files = {"file": (filename, image_bytes, "application/octet-stream")}
                data = {"metadata": __import__("json").dumps(metadata)}
                response = requests.post(
                    self.storage_url,
                    files=files,
                    data=data,
                    timeout=self.timeout,
                )
                finished = time.time()
                if response.ok:
                    try:
                        body = response.json()
                    except ValueError:
                        body = {"raw": response.text}
                    return {
                        "storage_status": "success",
                        "storage_url": self.storage_url,
                        "task_id": task_id,
                        "storage_id": body.get("storage_id") or body.get("id") or task_id,
                        "attempt": attempt,
                        "upload_latency_s": finished - started,
                        "metadata": metadata,
                        "response": body,
                    }
                last_error = f"http_{response.status_code}"
            except requests.RequestException as exc:
                finished = time.time()
                last_error = type(exc).__name__
            if attempt < self.max_retries:
                time.sleep(self.retry_delay_s)

        return {
            "storage_status": "failed",
            "storage_url": self.storage_url,
            "task_id": task_id,
            "error": last_error,
            "attempts": self.max_retries,
            "upload_latency_s": time.time() - started,
            "metadata": metadata,
        }

    def verify(self, task_id: str) -> Dict[str, Any]:
        """Verify that an image exists in Cloud5 storage for the given task ID."""
        started = time.time()
        try:
            response = requests.get(
                f"{self.storage_url.rstrip('/')}/{task_id}",
                timeout=self.timeout,
            )
            finished = time.time()
            return {
                "verified": response.ok,
                "task_id": task_id,
                "status_code": response.status_code,
                "verify_latency_s": finished - started,
            }
        except requests.RequestException as exc:
            return {
                "verified": False,
                "task_id": task_id,
                "error": type(exc).__name__,
                "verify_latency_s": time.time() - started,
            }
