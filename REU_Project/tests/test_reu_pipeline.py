import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "REU_GRU_GAT_MILP"))

from reu_decision_core import (  # noqa: E402
    MultiObjectiveMILP,
    SafetyFeasibilityLayer,
    build_task,
    evaluate_system,
    process_reu_task,
    refresh_prediction_cache,
)
from prediction.cache import PredictionCache  # noqa: E402
from prediction.gru_model import GRUInference  # noqa: E402
from topology.gat_model import GATInference  # noqa: E402
from topology.topology_builder import build_adjacency  # noqa: E402
from scheduling.ppo_scheduler import PPOEdgeScheduler  # noqa: E402
from execution.executors import (  # noqa: E402
    execute_local,
    execute_task,
    get_local_classifier,
    upload_to_cloud_storage,
)
from execution.cloud_storage import CloudStorageClient  # noqa: E402


class StaticMonitor:
    def collect(self):
        return {
            "local": {
                "utilization": 1.0,
                "queue": 1.0,
                "compute_capacity": 5.0e9,
                "bandwidth_mbps": 20.0,
                "rtt_ms": 18.0,
            },
            "edge": [
                {
                    "id": "edge-slow",
                    "utilization": 0.2,
                    "queue": 0.4,
                    "compute_capacity": 2.5e9,
                    "bandwidth_mbps": 10.0,
                    "rtt_ms": 100.0,
                    "resource_state": 0.3,
                    "cost": 1.0,
                    "capacity": 1.0,
                    "availability": True,
                },
                {
                    "id": "edge-fast",
                    "utilization": 0.1,
                    "queue": 0.01,
                    "compute_capacity": 2.5e9,
                    "bandwidth_mbps": 100.0,
                    "rtt_ms": 10.0,
                    "resource_state": 0.2,
                    "cost": 1.0,
                    "capacity": 1.0,
                    "availability": True,
                },
            ],
            "cloud": [{"id": "cloud1", "availability": False, "capacity": 0.0}],
        }


class LocalOnlyMonitor:
    def collect(self):
        return {"local": {"utilization": 0.1, "queue": 0.1, "compute_capacity": 5.0e9}, "edge": [], "cloud": [{"availability": False}]}


class CloudOnlyMonitor:
    def collect(self):
        return {
            "local": {"utilization": 1.0, "queue": 10.0, "compute_capacity": 5.0e9},
            "edge": [],
            "cloud": [{"id": "cloud5", "availability": True, "utilization": 0.1, "queue": 0.0, "bandwidth_mbps": 150.0, "compute_capacity": 10.0e9, "rtt_ms": 20.0, "capacity": 1.0}],
        }


class REUPipelineTests(unittest.TestCase):
    def test_milp_selects_edge_tier_without_selecting_pod(self):
        result = MultiObjectiveMILP(build_task(data_mb=1.0), StaticMonitor().collect()).solve()
        self.assertEqual(result["tier_decision"], "edge")
        self.assertIn("edge-fast", {node["id"] for node in result["feasible_edge_nodes"]})
        self.assertNotIn("node", result)

    def test_milp_reports_infeasible_deadline(self):
        result = MultiObjectiveMILP(
            build_task(data_mb=1000.0, task_flops=1.0e15, deadline_ms=1.0),
            StaticMonitor().collect(),
        ).solve()
        self.assertFalse(result["feasible"])
        self.assertEqual(result["tier_decision"], "infeasible")

    def test_safety_rejects_late_candidate(self):
        node = StaticMonitor().collect()["edge"][0]
        accepted, reason = SafetyFeasibilityLayer().check(node, deadline_s=0.05, estimated_latency_s=0.2)
        self.assertFalse(accepted)
        self.assertEqual(reason, "deadline_violation")

    def test_pipeline_records_all_decision_stages(self):
        result = process_reu_task(build_task(), monitor=StaticMonitor())
        stages = [entry["stage"] for entry in result["decision_log"]]
        self.assertEqual(stages, ["Monitoring", "GRU", "GAT", "MILP", "PPO", "Safety", "Execution", "Feedback"])
        self.assertIn(result["final_tier"], {"edge", "cloud", "local"})
        self.assertIn("T_MILP", result["decision_overhead"])
        self.assertIsInstance(result["decision_overhead"]["total"], float)
        json.dumps(result)

    def test_local_branch_skips_ppo(self):
        result = process_reu_task(build_task(), monitor=LocalOnlyMonitor())
        self.assertEqual(result["final_tier"], "local")
        self.assertFalse(result["ppo_invoked"])
        self.assertEqual(result["decision_overhead"]["T_PPO"], 0.0)

    def test_cloud_branch_skips_ppo(self):
        result = process_reu_task(build_task(), monitor=CloudOnlyMonitor())
        self.assertEqual(result["final_tier"], "cloud")
        self.assertFalse(result["ppo_invoked"])

    def test_edge_branch_invokes_ppo_then_safety(self):
        result = process_reu_task(build_task(), monitor=StaticMonitor())
        self.assertEqual(result["milp_tier_decision"], "edge")
        self.assertTrue(result["ppo_invoked"])
        self.assertEqual(result["final_tier"], "edge")
        self.assertIsNotNone(result["final_edge_node"])

    def test_system_metrics_are_numeric(self):
        metrics = evaluate_system([0.1, 0.2, 0.3], [0.5, 0.2, 0.5], [10, 12, 11], [0.4, 0.5, 0.6])
        self.assertAlmostEqual(metrics["latency_mean"], 0.2)
        self.assertEqual(metrics["deadline_miss_rate"], 0.0)
        self.assertTrue(np.isfinite(metrics["p95_latency_ms"]))

    def test_prediction_cache_reuses_refresh(self):
        cache = PredictionCache(refresh_interval_s=60.0)
        first = process_reu_task(build_task(), monitor=StaticMonitor(), cache=cache)
        second = process_reu_task(build_task(), monitor=StaticMonitor(), cache=cache)
        self.assertEqual(first["decision_log"][0]["stage"], second["decision_log"][0]["stage"])
        self.assertEqual(second["decision_overhead"]["T_GRU"], 0.0)
        self.assertEqual(second["decision_overhead"]["T_GAT"], 0.0)
        self.assertGreater(first["refresh_overhead"]["T_GRU"], 0.0)
        self.assertGreater(second["refresh_overhead"]["T_GRU"], 0.0)

    def test_periodic_refresh_publishes_trained_predictions(self):
        cache = PredictionCache(refresh_interval_s=5.0)
        snapshot = refresh_prediction_cache(StaticMonitor(), cache)
        self.assertIs(cache.get(), snapshot)
        self.assertEqual(len(snapshot.predictions), 2)
        self.assertEqual(snapshot.gru_status, "checkpoint_loaded")
        self.assertEqual(snapshot.gat_status, "checkpoint_loaded")
        self.assertEqual(snapshot.embeddings.shape[0], 2)

    def test_trained_gru_and_gat_checkpoints_load(self):
        gru_path = PROJECT_ROOT / "models" / "gru" / "gru_checkpoint.pt"
        gat_path = PROJECT_ROOT / "models" / "gat" / "gat_checkpoint.pt"
        if not gru_path.exists() or not gat_path.exists():
            self.skipTest("trained model checkpoints are not included")
        gru = GRUInference(gru_path)
        prediction = gru.predict([[0.3, 0.6, 0.0, 0.2, 0.45, 0.0]] * 10)
        self.assertEqual(gru.status, "checkpoint_loaded")
        self.assertTrue(np.isfinite(prediction["utilization"]))
        gat = GATInference(gat_path)
        nodes = [
            {"id": "a", "rtt_ms": 2.0, "utilization": 0.2, "queue": 0.0, "resource_state": 0.3, "capacity": 1.0},
            {"id": "b", "rtt_ms": 8.0, "utilization": 0.5, "queue": 0.0, "resource_state": 0.5, "capacity": 1.0},
            {"id": "c", "rtt_ms": 30.0, "utilization": 0.7, "queue": 0.0, "resource_state": 0.7, "capacity": 1.0},
        ]
        adjacency, topology_status = build_adjacency(nodes)
        self.assertTrue(np.all(np.diag(adjacency) > 0.0))
        self.assertGreater(np.count_nonzero(adjacency - np.eye(3)), 0)
        self.assertIn("measured_rtt_knn", topology_status)
        features = np.zeros((3, 10), dtype=np.float32)
        embeddings, scores, status = gat.represent(features, adjacency)
        self.assertEqual(status, "checkpoint_loaded")
        self.assertEqual(embeddings.shape[0], 3)
        self.assertEqual(scores.shape, (3,))

    def test_maskable_ppo_loads_and_obeys_edge_mask(self):
        checkpoint = PROJECT_ROOT / "models" / "ppo" / "ppo_policy.zip"
        if not checkpoint.exists():
            self.skipTest("trained PPO checkpoint is not included")
        try:
            import sb3_contrib  # noqa: F401
        except ImportError:
            self.skipTest("sb3-contrib is not installed in this Python environment")
        scheduler = PPOEdgeScheduler(checkpoint)
        self.assertEqual(scheduler.status, "checkpoint_loaded")
        count = int(scheduler.policy.action_space.n)
        self.assertEqual(count, 10)
        nodes = [{"id": f"edge{index + 1}"} for index in range(count)]
        observation = np.zeros(scheduler.policy.observation_space.shape, dtype=np.float32)
        mask = [False] * count
        mask[8] = True
        selected, info = scheduler.select(nodes, observation, mask)
        self.assertEqual(selected["id"], "edge9")
        self.assertEqual(info["action"], 8)


class TestLocalClassifier(unittest.TestCase):
    def test_local_classifier_loads(self):
        classifier = get_local_classifier()
        self.assertIn(classifier.status, ("checkpoint_loaded", "checkpoint_missing"))

    def test_local_classify_returns_valid_result(self):
        classifier = get_local_classifier()
        if classifier.status != "checkpoint_loaded":
            self.skipTest("local classifier checkpoint not available")
        with open(PROJECT_ROOT / "test.jpg", "rb") as f:
            image_bytes = f.read()
        result = classifier.classify(image_bytes)
        self.assertIn("class", result)
        self.assertIn("confidence", result)
        self.assertIn("inference_ms", result)
        self.assertIn("feasible", result)
        self.assertTrue(result["feasible"])
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertIsInstance(result["class"], str)

    def test_execute_local_returns_classification(self):
        task = {"payload": b"", "filename": "test.jpg", "task_id": "test-local", "data_mb": 0.1}
        result = execute_local(task, "simulation")
        self.assertEqual(result["tier"], "local")
        self.assertEqual(result["mode"], "simulation")
        self.assertIn("feasible", result)
        self.assertIn("digest", result)


class TestCloudStorage(unittest.TestCase):
    def test_storage_client_idempotent_task_id(self):
        client = CloudStorageClient()
        image_bytes = b"fake image data"
        task_id_1 = client._stable_task_id(image_bytes, "test.jpg")
        task_id_2 = client._stable_task_id(image_bytes, "test.jpg")
        task_id_3 = client._stable_task_id(b"different data", "test.jpg")
        self.assertEqual(task_id_1, task_id_2)
        self.assertNotEqual(task_id_1, task_id_3)

    def test_storage_upload_succeeds_when_cloud_reachable(self):
        client = CloudStorageClient(timeout=5.0, max_retries=2)
        result = client.upload(
            image_bytes=b"fake image",
            filename="test.jpg",
            task_id="test-task",
            tier="local",
        )
        # Cloud5 is reachable; storage should report success
        self.assertEqual(result["storage_status"], "success")
        self.assertIn("task_id", result)
        self.assertEqual(result["task_id"], "test-task")
        self.assertIn("storage_id", result)

    def test_storage_verify_failed_when_cloud_unreachable(self):
        client = CloudStorageClient(timeout=1.0)
        result = client.verify("nonexistent-task")
        self.assertFalse(result["verified"])
        self.assertIn("task_id", result)


class TestExecuteTaskStorage(unittest.TestCase):
    def test_execute_task_simulation_includes_storage_skipped(self):
        task = {
            "payload": b"fake image",
            "filename": "test.jpg",
            "task_id": "test-storage",
            "data_mb": 0.1,
        }
        result = execute_task("local", None, task, mode="simulation", upload_storage=True)
        self.assertEqual(result["tier"], "local")
        self.assertIn("storage", result)
        self.assertEqual(result["storage"]["storage_status"], "skipped")

    def test_pipeline_includes_storage_in_result(self):
        task = build_task(data_mb=0.0367, task_flops=1.2e8, deadline_ms=1000.0)
        with open(PROJECT_ROOT / "test.jpg", "rb") as f:
            task["payload"] = f.read()
        task["filename"] = "test.jpg"
        cache = PredictionCache(refresh_interval_s=5.0)
        result = process_reu_task(task, monitor=LocalOnlyMonitor(), cache=cache)
        self.assertIn("result", result)
        execution = result["result"]
        self.assertIn("storage", execution)
        self.assertIn("storage_status", execution["storage"])


class TestEdgeTierExecution(unittest.TestCase):
    def test_edge_branch_executes_and_records_storage(self):
        task = build_task(data_mb=0.0367, task_flops=1.2e8, deadline_ms=5000.0)
        with open(PROJECT_ROOT / "test.jpg", "rb") as f:
            task["payload"] = f.read()
        task["filename"] = "test.jpg"
        edge_nodes = [
            {
                "id": "edge1",
                "base_url": "http://172.16.23.129:30081",
                "predict_path": "/predict",
                "utilization": 0.2,
                "memory_utilization": 0.3,
                "queue": 0.1,
                "compute_capacity": 1.0,
                "bandwidth_mbps": 50.0,
                "rtt_ms": 3.0,
                "resource_state": 0.25,
                "capacity": 1.0,
                "availability": True,
            },
        ]
        state = {
            "local": {"utilization": 0.99, "queue": 10.0, "compute_capacity": 4.0},
            "edge": edge_nodes,
            "cloud": [{"id": "cloud5", "availability": True}],
        }
        cache = PredictionCache(refresh_interval_s=5.0)
        result = process_reu_task(task, monitor=MagicMockMonitor(state), cache=cache)
        self.assertEqual(result["milp_tier_decision"], "edge")
        self.assertTrue(result["ppo_invoked"])
        execution = result.get("result", {})
        self.assertIn("storage", execution)


class MagicMockMonitor:
    def __init__(self, state):
        self.state = state
        self.config = {"execution_mode": "testbed"}

    def collect(self):
        return self.state


class TestStorageIntegration(unittest.TestCase):
    def test_upload_to_cloud_storage_returns_dict(self):
        result = upload_to_cloud_storage(
            image_bytes=b"test image",
            filename="test.jpg",
            task_id="test-upload",
            tier="local",
        )
        self.assertIsInstance(result, dict)
        self.assertIn("storage_status", result)
        self.assertIn("task_id", result)
        self.assertEqual(result["task_id"], "test-upload")


if __name__ == "__main__":
    unittest.main()
