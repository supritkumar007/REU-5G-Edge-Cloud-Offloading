from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class GATNetwork(nn.Module):
    def __init__(self, input_size: int = 10, hidden_size: int = 16):
        super().__init__()
        self.projection = nn.Linear(input_size, hidden_size)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        projected = self.projection(features)
        embeddings = []
        for index in range(projected.size(0)):
            neighbors = adjacency[index].nonzero(as_tuple=False).flatten()
            neighbor_features = projected[neighbors]
            pairs = torch.cat([projected[index].expand_as(neighbor_features), neighbor_features], dim=-1)
            weights = torch.softmax(self.attention(pairs).flatten(), dim=0)
            embeddings.append((weights.unsqueeze(-1) * neighbor_features).sum(dim=0))
        embedding_tensor = torch.stack(embeddings)
        suitability = torch.sigmoid(self.output(embedding_tensor)).flatten()
        return embedding_tensor, suitability


class GATInference:
    """Checkpoint-backed topology representation with a deterministic graph fallback."""

    def __init__(self, checkpoint: Path | str | None = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.model: GATNetwork | None = None
        self.mean = np.zeros(10, dtype=np.float32)
        self.std = np.ones(10, dtype=np.float32)
        self.status = "deterministic_graph_fallback"
        if self.checkpoint and self.checkpoint.exists():
            checkpoint_data = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
            state_dict = checkpoint_data.get("state_dict", checkpoint_data) if isinstance(checkpoint_data, dict) else checkpoint_data
            hidden_size = int(checkpoint_data.get("hidden_size", 16)) if isinstance(checkpoint_data, dict) else 16
            model = GATNetwork(hidden_size=hidden_size).to(self.device)
            model.load_state_dict(state_dict)
            if isinstance(checkpoint_data, dict):
                self.mean = np.asarray(checkpoint_data.get("normalizer_mean", self.mean), dtype=np.float32)
                self.std = np.asarray(checkpoint_data.get("normalizer_std", self.std), dtype=np.float32)
                if self.mean.shape != (10,) or self.std.shape != (10,):
                    raise ValueError("GAT checkpoint scaler dimensions do not match model features")
                self.std = np.maximum(self.std, 1e-6)
            model.eval()
            self.model = model
            self.status = "checkpoint_loaded"

    def represent(self, features: np.ndarray, adjacency: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
        if features.ndim != 2 or adjacency.shape != (features.shape[0], features.shape[0]):
            raise ValueError("GAT features and adjacency dimensions do not match")
        if self.model is not None:
            normalized_features = (features - self.mean) / self.std
            with torch.no_grad():
                embeddings, suitability = self.model(
                    torch.tensor(normalized_features, dtype=torch.float32, device=self.device),
                    torch.tensor(adjacency, dtype=torch.float32, device=self.device),
                )
            return embeddings.cpu().numpy(), suitability.cpu().numpy(), self.status

        normalized = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-6)
        weights = adjacency / np.maximum(adjacency.sum(axis=1, keepdims=True), 1e-6)
        embeddings = weights @ normalized
        suitability = 1.0 / (1.0 + np.exp(-(embeddings.mean(axis=1))))
        return embeddings.astype(np.float32), suitability.astype(np.float32), self.status
