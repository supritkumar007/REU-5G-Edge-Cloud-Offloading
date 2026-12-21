from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

FEATURE_NAMES = ("utilization", "memory_utilization", "queue", "bandwidth_mbps", "resource_state", "workload_state")


class GRUNetwork(nn.Module):
    def __init__(self, input_size: int = len(FEATURE_NAMES), hidden_size: int = 32, output_size: int = len(FEATURE_NAMES)):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, output_size)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(features)
        return features[:, -1, :] + self.head(output[:, -1, :])


class GRUInference:
    """Checkpoint-backed GRU inference with an explicit persistence fallback."""

    def __init__(self, checkpoint: Path | str | None = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.model: GRUNetwork | None = None
        self.status = "persistence_fallback"
        self.mean = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.std = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.blend_weights = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        if self.checkpoint and self.checkpoint.exists():
            model = GRUNetwork().to(self.device)
            checkpoint_data = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
            state_dict = checkpoint_data.get("state_dict", checkpoint_data) if isinstance(checkpoint_data, dict) else checkpoint_data
            model.load_state_dict(state_dict)
            if isinstance(checkpoint_data, dict):
                self.mean = np.asarray(checkpoint_data.get("normalizer_mean", self.mean), dtype=np.float32)
                self.std = np.asarray(checkpoint_data.get("normalizer_std", self.std), dtype=np.float32)
                self.blend_weights = np.asarray(checkpoint_data.get("blend_weights", self.blend_weights), dtype=np.float32)
                if self.mean.shape != (len(FEATURE_NAMES),) or self.std.shape != (len(FEATURE_NAMES),):
                    raise ValueError("GRU checkpoint scaler dimensions do not match model features")
                if self.blend_weights.shape != (len(FEATURE_NAMES),):
                    raise ValueError("GRU checkpoint blend dimensions do not match model features")
                self.std = np.maximum(self.std, 1e-6)
                self.blend_weights = np.clip(self.blend_weights, 0.0, 1.0)
            model.eval()
            self.model = model
            self.status = "checkpoint_loaded"

    @staticmethod
    def _row(node: Dict[str, Any]) -> np.ndarray:
        values = [
            float(node.get("utilization", 0.0)),
            float(node.get("memory_utilization", 0.0)),
            float(node.get("queue", 0.0)),
            float(node.get("bandwidth_mbps") or 0.0) / 100.0,
            float(node.get("resource_state", node.get("utilization", 0.0))),
            float(node.get("workload_state", node.get("active_requests", 0.0))),
        ]
        return np.asarray(values, dtype=np.float32)

    def predict(self, history: Sequence[Sequence[float]], rtt_ms: Optional[float] = None) -> Dict[str, float]:
        array = np.asarray(history, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"GRU history must have shape [window, {len(FEATURE_NAMES)}]")
        if self.model is None:
            prediction = array[-1].copy()
        else:
            normalized = (array - self.mean) / self.std
            tensor = torch.tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                normalized_prediction = self.model(tensor).cpu().numpy()[0]
            raw_prediction = normalized_prediction * self.std + self.mean
            prediction = array[-1] + self.blend_weights * (raw_prediction - array[-1])
        return {
            "utilization": float(np.clip(prediction[0], 0.0, 1.0)),
            "memory_utilization": float(np.clip(prediction[1], 0.0, 1.0)),
            "queue": float(max(prediction[2], 0.0)),
            "bandwidth_mbps": float(max(prediction[3], 0.0) * 100.0),
            "resource_state": float(np.clip(prediction[4], 0.0, 1.0)),
            "workload_state": float(max(prediction[5], 0.0)),
            "rtt_ms": rtt_ms,
            "model_status": self.status,
        }

    def predict_node(self, history: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        current_rtt = history[-1].get("rtt_ms") if history else None
        return self.predict([self._row(node) for node in history], current_rtt)


def regression_metrics(predictions: Sequence[Sequence[float]], targets: Sequence[Sequence[float]]) -> Dict[str, float]:
    difference = np.asarray(predictions, dtype=np.float32) - np.asarray(targets, dtype=np.float32)
    mse = float(np.mean(difference ** 2))
    return {"MSE": mse, "MAE": float(np.mean(np.abs(difference))), "RMSE": float(np.sqrt(mse))}
