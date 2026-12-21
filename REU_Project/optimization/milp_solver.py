from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pyomo.environ as pyo


class TierMILP:
    """Coarse tier admission: MILP selects Local, Edge, or Cloud only."""

    def __init__(self, task: Dict[str, Any], state: Dict[str, Any], predicted_edges: Optional[Sequence[Dict[str, Any]]] = None):
        self.task = task
        self.state = state
        self.predicted_edges = list(predicted_edges or state.get("edge", []))

    def _latency(self, node: Dict[str, Any], tier: str) -> float:
        data_mb = float(self.task.get("data_mb", 1.0))
        task_flops = float(self.task.get("task_flops", 1.2e9))
        calibrated_ms = node.get("calibrated_inference_latency_ms")
        calibration_payload_mb = float(node.get("calibration_payload_mb", 0.0))
        
        if tier == "local":
            capacity = max(float(node.get("compute_capacity", 1.0)), 1.0)
            available = max(1.0 - float(node.get("utilization", 1.0)), 0.05)
            return data_mb * 0.08 + task_flops / (capacity * available) * 1e-9
        
        if tier == "edge":
            # For edge, if we have calibrated latency, use it
            if calibrated_ms is not None and calibration_payload_mb > 0:
                # Separate inference time from upload time in calibrated latency
                # upload_time = calibration_payload_mb * 8 / bandwidth
                # inference_time = calibrated_latency - upload_time
                # For new task: latency = inference_time + new_upload_time
                calibrated_latency_s = float(calibrated_ms) / 1000.0
                # Estimate bandwidth from calibration: bandwidth = calibration_payload_mb * 8 / upload_time
                # Assume inference ~40ms, so upload_time = calibrated_ms - 40
                upload_ms = max(float(calibrated_ms) - 40.0, 1.0)
                bandwidth_mbps = calibration_payload_mb * 8.0 / (upload_ms / 1000.0)
                
                # Inference time (constant for given model)
                inference_time_s = max(float(calibrated_ms) - 40.0, 1.0) / 1000.0
                # New upload time for actual data size
                upload_time_s = data_mb * 8.0 / max(bandwidth_mbps, 0.1)
                latency = inference_time_s + upload_time_s
                return latency
            
            # Fallback to bandwidth-based calculation
            bandwidth = max(float(node.get("bandwidth_mbps") or 0.0), 1e-6) * 1e6
            capacity = max(float(node.get("compute_capacity") or 0.0), 1.0)
            available = max(1.0 - float(node.get("utilization", 1.0)), 0.05)
            rtt = float(node.get("rtt_ms") or 0.0) / 1000.0
            return data_mb * 8e6 / bandwidth + task_flops / (capacity * available) * 1e-9 + rtt
        
        # Cloud tier
        if calibrated_ms is not None and calibration_payload_mb > 0:
            calibrated_latency_s = float(calibrated_ms) / 1000.0
            upload_ms = max(float(calibrated_ms) - 40.0, 1.0)
            bandwidth_mbps = calibration_payload_mb * 8.0 / (upload_ms / 1000.0)
            
            inference_time_s = max(float(calibrated_ms) - 40.0, 1.0) / 1000.0
            upload_time_s = data_mb * 8.0 / max(bandwidth_mbps, 0.1)
            latency = inference_time_s + upload_time_s
            return latency
        
        # Cloud tier fallback
        bandwidth = max(float(node.get("bandwidth_mbps") or 0.0), 1e-6) * 1e6
        capacity = max(float(node.get("compute_capacity") or 0.0), 1.0)
        available = max(1.0 - float(node.get("utilization", 1.0)), 0.05)
        rtt = float(node.get("rtt_ms") or 0.0) / 1000.0
        return data_mb * 8e6 / bandwidth + task_flops / (capacity * available) * 1e-9 + rtt

    @staticmethod
    def _cost(node: Dict[str, Any], latency: float, tier: str) -> float:
        queue = float(node.get("queue", 0.0))
        utilization = float(node.get("utilization", 0.0))
        resource_cost = float(node.get("cost", 1.0 if tier != "cloud" else 2.0))
        topology_penalty = 0.1 * (1.0 - float(node.get("gat_suitability", 0.5))) if tier == "edge" else 0.0
        return latency + 0.25 * queue + 0.2 * utilization + 0.15 * resource_cost + topology_penalty

    def _edge_aggregate(self, deadline_s: float) -> Dict[str, Any]:
        candidates: List[Dict[str, Any]] = []
        for node in self.predicted_edges:
            latency = self._latency(node, "edge")
            memory = node.get("memory_utilization")
            resource_feasible = (
                float(node.get("utilization", 1.0)) < 0.95
                and (memory is None or float(memory) < 0.95)
                and float(node.get("queue", 0.0)) < 0.85
                and float(node.get("capacity", 0.0)) > 0.0
            )
            feasible = bool(node.get("availability", False)) and resource_feasible and latency <= deadline_s
            candidates.append({"id": node.get("id"), "latency_s": latency, "cost": self._cost(node, latency, "edge"), "feasible": feasible})
        feasible = [candidate for candidate in candidates if candidate["feasible"]]
        return {
            "feasible": bool(feasible),
            "minimum_latency_s": min((item["latency_s"] for item in feasible), default=None),
            "aggregate_utilization": sum(float(node.get("utilization", 1.0)) for node in self.predicted_edges) / max(len(self.predicted_edges), 1),
            "aggregate_queue": sum(float(node.get("queue", 0.0)) for node in self.predicted_edges) / max(len(self.predicted_edges), 1),
            "feasible_nodes": feasible,
            "candidates": candidates,
        }

    def solve(self) -> Dict[str, Any]:
        deadline_s = float(self.task.get("deadline_ms", 1000.0)) / 1000.0
        local = self.state.get("local", {})
        cloud = (self.state.get("cloud") or [{}])[0]
        local_latency = self._latency(local, "local")
        cloud_latency = self._latency(cloud, "cloud") if cloud.get("availability", False) else None
        edge = self._edge_aggregate(deadline_s)
        feasible = {
            "local": local_latency <= deadline_s,
            "edge": edge["feasible"],
            "cloud": cloud_latency is not None and cloud_latency <= deadline_s,
        }
        costs = {
            "local": self._cost(local, local_latency, "local") if feasible["local"] else None,
            "edge": min((item["cost"] for item in edge["feasible_nodes"]), default=None),
            "cloud": self._cost(cloud, cloud_latency, "cloud") if feasible["cloud"] and cloud_latency is not None else None,
        }
        available_tiers = [tier for tier, is_feasible in feasible.items() if is_feasible]
        if not available_tiers:
            return {
                "tier_decision": "infeasible",
                "y": {"local": 0, "edge": 0, "cloud": 0},
                "feasible_edge_nodes": edge["feasible_nodes"],
                "edge_aggregate": edge,
                "costs": costs,
                "latencies": {"local": local_latency, "edge": edge["minimum_latency_s"], "cloud": cloud_latency},
                "solver": "not_run",
                "feasible": False,
            }

        model = pyo.ConcreteModel()
        model.yL = pyo.Var(domain=pyo.Binary, bounds=(0, 1 if feasible["local"] else 0))
        model.yE = pyo.Var(domain=pyo.Binary, bounds=(0, 1 if feasible["edge"] else 0))
        model.yC = pyo.Var(domain=pyo.Binary, bounds=(0, 1 if feasible["cloud"] else 0))
        model.one_tier = pyo.Constraint(expr=model.yL + model.yE + model.yC == 1)
        model.objective = pyo.Objective(
            expr=(costs["local"] or 0.0) * model.yL + (costs["edge"] or 0.0) * model.yE + (costs["cloud"] or 0.0) * model.yC,
            sense=pyo.minimize,
        )
        solver = "solver_failed"
        try:
            pyo.SolverFactory("highs").solve(model)
            solver = "highs"
        except Exception:
            try:
                pyo.SolverFactory("cbc").solve(model)
                solver = "cbc"
            except Exception:
                pass

        if solver == "solver_failed":
            selected = min(available_tiers, key=lambda tier: costs[tier])
            solver_status = "fallback_after_solver_failure"
        else:
            selected = next(tier for tier, variable in (("local", model.yL), ("edge", model.yE), ("cloud", model.yC)) if pyo.value(variable) > 0.5)
            solver_status = solver
        return {
            "tier_decision": selected,
            "y": {"local": int(selected == "local"), "edge": int(selected == "edge"), "cloud": int(selected == "cloud")},
            "feasible_edge_nodes": edge["feasible_nodes"],
            "edge_aggregate": edge,
            "costs": costs,
            "latencies": {"local": local_latency, "edge": edge["minimum_latency_s"], "cloud": cloud_latency},
            "solver": solver_status,
            "feasible": True,
        }
