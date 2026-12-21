from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple


class SafetyLayer:
    def __init__(self, task_data_mb: Optional[float] = None):
        self.task_data_mb = task_data_mb

    def check(self, candidate: Optional[Dict[str, Any]], deadline_s: float, estimated_latency_s: Optional[float] = None) -> Tuple[bool, str]:
        if candidate is None:
            return False, "missing_candidate"
        if not candidate.get("availability", candidate.get("capacity", 0.0) > 0.0):
            return False, "service_unavailable"
        if float(candidate.get("utilization", 1.0)) >= 0.95:
            return False, "utilization_limit"
        if float(candidate.get("queue", 1.0)) >= 0.85:
            return False, "queue_limit"
        calibrated_payload = candidate.get("calibration_payload_mb")
        has_matching_calibration = (
            candidate.get("calibrated_inference_latency_ms") is not None
            and calibrated_payload is not None
            and self.task_data_mb is not None
            and float(calibrated_payload) >= self.task_data_mb
        )
        if float(candidate.get("bandwidth_mbps") or 0.0) <= 0.0 and not has_matching_calibration:
            return False, "bandwidth_unavailable"
        if float(candidate.get("capacity", 0.0)) <= 0.0:
            return False, "capacity_unavailable"
        if estimated_latency_s is not None and estimated_latency_s > deadline_s:
            return False, "deadline_violation"
        return True, "feasible"

    def fallback(self, nodes: Sequence[Dict[str, Any]], deadline_s: float, latency_fn) -> Optional[Dict[str, Any]]:
        for node in nodes:
            ok, _ = self.check(node, deadline_s, latency_fn(node))
            if ok:
                return node
        return None
