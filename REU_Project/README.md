# REU_Project

This folder contains the isolated REU update derived from the legacy MILP and MLSch code in the original project. The working 5G/Kubernetes/Edge/Cloud infrastructure remains untouched in the original workspace; the REU work is implemented here.

## Legacy-to-REU mapping

- MILP: pure tier selection plus existing Pyomo/HiGHS/CBC solver is preserved and updated to explicit feasibility checks and multi-objective cost with Local/Edge/Cloud one-hot selection.
- GNN: the old fixed-penalty heuristic is replaced with a dynamic GAT graph that produces topology-aware suitability without directly choosing the tier.
- MLSch: the legacy DQN routing path is retired and replaced by a PPO-based Edge-node selector that is actually invoked.
- Monitoring: a single unified Local/Edge/Cloud monitor is introduced to normalize utilization, queue, compute capacity, bandwidth, RTT, and resource state.

## Final flow

Monitoring -> GRU -> GAT -> MILP -> PPO -> Safety -> Execution -> Feedback

## Notes

- Local execution remains a real path.
- Edge execution still goes through Kubernetes/MicroK8s nodes where they exist.
- Cloud execution remains via the working Cloud inference path.
- No complete infrastructure rebuild is attempted.

## Current implementation

- `monitoring/monitor.py` collects measured Edge CPU, memory, active requests, availability, and request RTT from the configured services. Missing queue, bandwidth, and Cloud metrics are explicitly labeled unavailable or estimated.
- `prediction/` contains checkpoint-aware GRU inference, chronological training support, and a versioned prediction cache refreshed every five seconds by the CoreEdge scheduler worker. Task-time refresh remains the recovery path if the worker/cache is stale.
- `topology/` builds a self-looped RTT-derived Edge graph and contains checkpoint-aware GAT inference and training support.
- `optimization/milp_solver.py` performs tier-only Local/Edge/Cloud admission. It returns one-hot tier variables and the feasible Edge-node set; it does not select an Edge pod.
- `scheduling/` contains an Edge-only action-masked PPO adapter, training entrypoint, and safety layer. The deployed checkpoint is loaded; when missing or invalid, the scheduler reports fallback and Safety chooses only from feasible Edge nodes.
- `execution/executors.py` separates labeled simulation mode from testbed mode. Testbed mode sends Edge/Cloud tasks to `/predict` and records actual request timing.
- `REU_GRU_GAT_MILP/reu_decision_core.py` preserves the existing API while orchestrating the separated modules.
- `REU_PPO/reu_scheduler.py` runs the CoreEdge FastAPI decision service with `/health`, `/state`, `/models`, `/decision`, and `/predict`.
- `evaluation/connectivity_probe.py` records Edge and Cloud reachability in JSON.
- `tests/test_reu_pipeline.py` covers Local, Cloud, Edge, MILP tier separation, safety, and metrics behavior.

### Verified testbed baseline

- All ten Edge `/metrics`, `/health`, `/model_info`, and multipart `/predict` endpoints respond successfully from CoreEdge.
- Edge `/predict` returned HTTP 405 for GET, confirming that it is a POST endpoint.
- A multipart image POST to `/predict` returned HTTP 200 on all nine Edge services. A non-image payload returned HTTP 500, so task-format validation is required.
- Cloud5's actual inference API is `http://172.16.23.128:8000/predict`; `/status` and `/metrics` on port 8000 provide telemetry. Port `8080/data` is the separate storage upload endpoint, not the Cloud inference tier. The Cloud VM gateway is `172.16.23.2`.

### Edge worker deployment package

- `edgenode_deployment/` contains a dedicated CNN inference worker image and ten individual Edge Deployment/NodePort definitions.
- The image name is `supritkumar17/reu-edge-inference:1.0.0`, distinct from the legacy `amogh0709/fastapi-application:v5` image.
- The package does not alter the legacy source project. Review `edgenode_deployment/DEPLOYMENT.md` before rebuilding or publishing; its ten Deployments are active in the current MicroK8s cluster.
- Edge10 is mapped to `172.16.23.129:30091`; port `30084` remains reserved for the scheduler.
- The new image is active in MicroK8s via direct containerd import. All ten Edge health checks and image classification requests succeeded. Docker Hub push completed for tag `1.0.0` with digest `sha256:778d82f4c1de1ff635ea2f36104c32d7c8e11309236c8046f9be01d60211ea72`; independent manifest inspection later timed out.
- The unused `amogh0709/fastapi-application:v5` image was removed from local Docker and MicroK8s after confirming no live Deployment referenced it; the scheduler and unrelated images were preserved.
- The CoreEdge scheduler is deployed on the existing `scheduler-service` NodePort `30084`; image `1.3.0` includes the trained GRU/GAT/MaskablePPO checkpoints and periodic five-second telemetry/GRU/GAT refresh worker. `/models` reports all checkpoints loaded, and cached backend health reports all ten Edge nodes plus Cloud5 available.
- Scheduler image `1.3.0` was pushed to Docker Hub with digest `sha256:2aecdbca1f71d46a80e9489e8000202cc7f922a0b6c640ca88832ea8014a3b0f` and is active in MicroK8s. A live task selected Edge with HiGHS, PPO selected `edge9`, Safety accepted it, and Edge returned `airplane` (HTTP 200) in 48.5 ms. Per-task decision overhead was 32.1 ms; refresh overhead was separately recorded at 196.9 ms.
- GRU, GAT and MaskablePPO checkpoints are trained from measured Edge telemetry and pass local loader/action-mask checks. Their short-window results are preliminary; GRU did not beat persistence on the held-out test. Details are in [models/README.md](models/README.md). No system-level improvement claim is made.

### Model status

The API exposes `/models` and reports checkpoint status. Inference falls back explicitly if files are missing or fail to load; such fallback runs are not trained-model results.

### Run

Run the isolated tests with:

```bash
python3 -m unittest discover -s tests -v
```

Run a fresh connectivity probe with:

```bash
python3 -m evaluation.connectivity_probe
```

Set `REU_EXECUTION_MODE=testbed` only after Edge and Cloud connectivity, model checkpoints, and task endpoints have been verified. The default checked-in mode is `simulation`.
