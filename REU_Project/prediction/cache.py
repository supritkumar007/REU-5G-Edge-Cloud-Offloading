from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class PredictionSnapshot:
    state: Dict[str, Any]
    predictions: Any
    embeddings: Any
    suitability: Any
    refreshed_at: float
    refresh_overhead: Dict[str, Any]
    gru_status: str
    gat_status: str
    topology_status: str


class PredictionCache:
    """Thread-safe versioned cache for periodic GRU/GAT refreshes."""

    def __init__(self, refresh_interval_s: float = 5.0):
        self.refresh_interval_s = refresh_interval_s
        self._snapshot: Optional[PredictionSnapshot] = None
        self._lock = threading.Lock()

    def get(self) -> Optional[PredictionSnapshot]:
        with self._lock:
            return self._snapshot

    def is_stale(self) -> bool:
        snapshot = self.get()
        return snapshot is None or time.time() - snapshot.refreshed_at >= self.refresh_interval_s

    def publish(self, snapshot: PredictionSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot

    def age_s(self) -> Optional[float]:
        snapshot = self.get()
        return None if snapshot is None else max(0.0, time.time() - snapshot.refreshed_at)
