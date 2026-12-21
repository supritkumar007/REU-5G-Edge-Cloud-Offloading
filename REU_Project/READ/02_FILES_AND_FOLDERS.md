# REU Project: Files and Folders Structure

## 1. Root Directory Structure

```
/home/coreedge/Desktop/REU_Project/
├── README.md                           # Main project documentation
├── requirements.txt                    # Root Python dependencies
├── UE_TESTING_GUIDE.md                 # End-to-end UE testing guide with commands
├── dummy.txt                           # Machine details (host, CoreEdge, Cloud5)
├── test.jpg                            # Test image for classification
├── config/                             # Configuration files
│   ├── testbed.yaml                    # Master configuration: IPs, ports, model paths
│   └── edge_latency_calibration.yaml   # Per-edge measured latency calibration
├── data/                               # Training/telemetry data
│   └── telemetry/
│       └── edge_history.json           # Collected Edge metrics corpus
├── models/                             # Trained model checkpoints
│   ├── gru/
│   │   ├── gru_checkpoint.pt           # GRU trained checkpoint
│   │   └── gru_checkpoint.metrics.json # GRU training/evaluation metrics
│   ├── gat/
│   │   ├── gat_checkpoint.pt           # GAT trained checkpoint
│   │   └── gat_checkpoint.metrics.json # GAT training/evaluation metrics
│   ├── ppo/
│   │   ├── ppo_policy.zip              # MaskablePPO trained policy
│   │   └── ppo_policy.metrics.json     # PPO evaluation metrics
│   ├── local/
│   │   └── local_classifier.pt         # Local PyTorch CNN classifier checkpoint
│   ├── training_report.json            # Combined training report
│   └── README.md                       # Model documentation
├── monitoring/                         # Telemetry collection
│   └── monitor.py                      # UnifiedMonitor: Edge/Cloud/RAN metrics
├── prediction/                         # GRU prediction module
│   ├── gru_model.py                    # GRU network + inference
│   ├── gru_training.py                 # GRU training script
│   ├── telemetry_data.py               # Corpus collection, GRU windows, chronological splits
│   ├── collect_training_data.py        # CLI to export live telemetry corpus
│   └── cache.py                        # Thread-safe PredictionCache with 5s refresh
├── topology/                           # GAT topology module
│   ├── gat_model.py                    # GAT network + inference
│   ├── gat_training.py                 # GAT training script
│   └── topology_builder.py             # RTT-based kNN graph + feature construction
├── optimization/                       # MILP optimization
│   └── milp_solver.py                  # TierMILP: Tier-only MILP (HiGHS/CBC)
├── scheduling/                         # PPO scheduler + Safety
│   ├── ppo_scheduler.py                # MaskablePPO edge selector with action masking
│   ├── ppo_training.py                 # PPO training with baselines
│   ├── ppo_environment.py              # Gym environment for Edge scheduling
│   └── safety.py                       # SafetyLayer with feasibility checks + fallback
├── execution/                          # Execution layer (local/edge/cloud/storage)
│   ├── executors.py                    # Local/Remote execution + Cloud5 storage upload
│   ├── cloud_storage.py                # Cloud5 storage client (retry, idempotency)
│   └── train_local_classifier.py       # Local CNN classifier training script
├── evaluation/                         # Training/evaluation scripts
│   ├── train_reu_models.py             # End-to-end training pipeline (GRU→GAT→PPO)
│   ├── connectivity_probe.py           # Edge/Cloud reachability probe
│   ├── benchmarks.py                   # Baseline comparison utilities
│   └── connectivity_latest.json        # Last connectivity probe results
├── tests/                              # Unit/integration tests
│   └── test_reu_pipeline.py            # 22 unit tests: all components
├── REU_GRU_GAT_MILP/                   # Core decision logic
│   ├── reu_decision_core.py            # Main orchestrator (Monitor→GRU→GAT→MILP→PPO→Safety→Exec)
│   └── requirements.txt                # Core ML dependencies
├── REU_PPO/                            # Scheduler API + deployment
│   ├── reu_scheduler.py                # FastAPI server (port 5001 container, 30084 NodePort)
│   ├── scheduler-deployment.yaml       # K8s Deployment for scheduler (image 1.3.0 → 1.3.1 updated)
│   ├── scheduler-service.yaml          # K8s Service (NodePort 30084)
│   ├── edge-node9.yaml                 # Example Edge node K8s manifest
│   ├── edge-node9-service.yaml         # Example Edge service K8s manifest
│   ├── requirements.txt                # Scheduler dependencies
│   ├── requirements-scheduler.txt      # Scheduler dependencies
│   └── Dockerfile                      # Scheduler container image
├── edgenode_deployment/                # Edge node K8s manifests
│   ├── edge-deployments.yaml           # 10 Edge Deployments + Services (NodePorts 30081-30091)
│   ├── Dockerfile                      # Edge inference container (TensorFlow + FastAPI)
│   ├── server.py                       # Edge inference server (TF CNN + FastAPI + metrics)
│   ├── requirements.txt                # Edge dependencies
│   ├── cnn_model_converted.h5          # CNN model (CIFAR-10 classifier)
│   ├── .dockerignore                   # Docker ignore rules
│   └── DEPLOYMENT.md                   # Deployment instructions
├── Litrature survey/                   # Reference research papers (10 papers)
│   ├── REU2024-Offloading Strategy Based on Graph.pdf
│   ├── REU2024-Deep Reinforcement Learning techniques.pdf
│   ├── REU2025-Multi objective reinforcement.pdf
│   ├── REU2025-Graph_Neural_Network.pdf
│   ├── REU2025-Computation Offloading and Resource.pdf
│   ├── REU2025-A Deep Reinforcement Learning.pdf
│   ├── REU2026-Towards intelligent edge computing.pdf
│   ├── REU2026-An adaptive deep reinforcement.pdf
│   ├── REU2026-Adaptive and intelligent.pdf
│   └── REU2026-EdgeAutoOffloadAI.pdf
├── REU_Review1.pptx                    # Review presentation (math model, architecture)
├── REU_SystemArch.png                  # System architecture reference image
├── READ.zip                            # Archived documentation
└── READ/                               # Documentation (this folder)
    ├── 01_PROJECT_DETAILS.md           # Project overview, architecture, components
    ├── 02_FILES_AND_FOLDERS.md         # This file: project structure
    ├── 03_IMPLEMENTATION_DETAILS.md    # Model math, API, deployment, status
    └── 04_RESULTS_AND_ANALYSIS.md      # Experimental results, limitations, conclusions
```

---

## 2. New Files Added (REU Implementation)

| File | Purpose |
|------|---------|
| `execution/cloud_storage.py` | Cloud5 storage client with retry, idempotency, and verification |
| `execution/train_local_classifier.py` | Local PyTorch CNN classifier training script |
| `models/local/local_classifier.pt` | Trained local image classifier checkpoint |
| `UE_TESTING_GUIDE.md` | End-to-end UE testing guide with copy-paste commands |

---

## 3. Modified Files (REU Implementation)

| File | Changes |
|------|---------|
| `execution/cloud_storage.py` | NEW — Cloud5 storage client with retry, idempotency, and verification |
| `execution/executors.py` | Added local PyTorch CNN classification, Cloud5 storage upload for all tiers, retry/idempotency |
| `execution/train_local_classifier.py` | NEW — Local PyTorch CNN classifier training script |
| `models/local/local_classifier.pt` | NEW — Trained local image classifier checkpoint |
| `REU_PPO/reu_scheduler.py` | Enhanced /predict API response with task_id, classification, storage status, storage ID, overhead |
| `REU_PPO/scheduler-deployment.yaml` | Updated image tag from 1.3.0 to 1.3.1 |
| `tests/test_reu_pipeline.py` | Expanded from 12 to 22 tests: local classifier, storage, end-to-end pipeline |
| `READ/01_PROJECT_DETAILS.md` | Updated with literature survey comparison, novelties, Cloud5 verified |
| `READ/04_RESULTS_AND_ANALYSIS.md` | Updated with UE test results, Open5GS metrics, Cloud5 storage verification |

---

## 4. Kubernetes Deployment Mapping

| Component | K8s Resource | Image | Ports |
|-----------|--------------|-------|-------|
| Scheduler | Deployment `scheduler` | `supritkumar17/reu-decision-scheduler:1.3.0` (running) / 1.3.1 (updated YAML) | 5001 (container), 30084 (NodePort) |
| Edge 1-10 | Deployments `edge-node1`...`edge-node10` | `supritkumar17/reu-edge-inference:1.0.0` | 8000 (container), 30081-30091 (NodePort) |
| Scheduler Service | Service `scheduler-service` | NodePort 30084 | |
| Edge Services | Services `edge-service1`...`edge-service10` | NodePorts 30081-30091 | |

### Service Connectivity
```
Client → 172.16.23.129:30084 (scheduler-service) OR :5001 (local)
    │
    ├── Scheduler (CoreEdge) → Decision Pipeline
    │       │
    │       ├── Local: PyTorch CNN on CoreEdge VM
    │       ├── Edge: POST http://172.16.23.129:30081-30091/predict
    │       └── Cloud: POST http://172.16.23.142:8000/predict (verified)
    │
    │   ALL TIERS → Cloud5 Storage: POST http://172.16.23.142:8080/data (verified)
    │
    └── Edge Pods (10) → 172.16.23.129:30081-30091
            │
            └── Edge Server (FastAPI + TF CNN) → /predict, /metrics, /status
```

---

## 5. Service Health Endpoints

| Service | Health Endpoint | Metrics Endpoint | Inference Endpoint | Storage Endpoint |
|---------|-----------------|------------------|-------------------|-----------------|
| Scheduler | `GET /health` (port 30084/5001) | `GET /state` | `POST /predict` | N/A |
| Edge (x10) | `GET /health` (ports 30081-30091) | `GET /metrics` | `POST /predict` | N/A |
| Cloud5 Inference | `GET /status` (port 8000) | `GET /metrics` (port 8000) | `POST /predict` (port 8000) | N/A |
| Cloud5 Storage | N/A | N/A | N/A | `POST /data` (port 8080) |
| Open5GS AMF | - | `:9090/metrics` | - | - |

**Cloud5 VM verified reachable**: Both ports 8000 and 8080 responding. Storage files stored in container `/app/uploads/`.

---

## 6. API Endpoints (REU Scheduler)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `POST /predict` | POST | Submit image for task offloading. Returns task ID, tier, node, classification, latency, storage status, overheads. |
| `GET /health` | GET | Scheduler health, edge/cloud availability, RAN state, model status |
| `GET /state` | GET | Full system state from UnifiedMonitor |
| `GET /models` | GET | Model checkpoint status (GRU, GAT, PPO) |
| `GET /decision` | GET | Last decision record |

### POST /predict Response Example (Cloud Tier)
```json
{
  "scheduler": "REU",
  "task_id": "task-1793359529933866611",
  "final_tier": "cloud",
  "final_edge_node": null,
  "classification": {"class": "airplane", "current_requests": 1},
  "latency_ms": 65.25,
  "storage_status": "success",
  "storage_id": "task-1793359529933866611",
  "storage_upload_latency_ms": 138.79,
  "decision_overhead_ms": 12.42,
  "decision": {
    "milp_tier_decision": "cloud",
    "ppo_invoked": false,
    "fallback": null,
    "deadline_met": true,
    "storage": {
      "storage_status": "success",
      "storage_id": "task-1793359529933866611",
      "upload_latency_s": 0.139,
      "metadata": {
        "task_id": "task-1793359529933866611",
        "tier": "cloud",
        "image_size_bytes": 173615,
        "image_sha256": "3fa05623ed3e434acc398088e00af54a0b3626f1c44327d5531475e832b19ff3"
      }
    }
  }
}
```

### POST /predict Response Example (Edge Tier)
```json
{
  "scheduler": "REU",
  "task_id": "task-1793360872254288892",
  "final_tier": "edge",
  "final_edge_node": {"id": "edge9", "base_url": "http://172.16.23.129:30090"},
  "classification": {"class": "cat", "confidence": 0.664, "inference_ms": 36.67},
  "latency_ms": 39.46,
  "storage_status": "success",
  "storage_id": "task-1793360872254288892",
  "decision_overhead_ms": 49.94,
  "decision": {
    "milp_tier_decision": "edge",
    "ppo_invoked": true,
    "ppo_action": {"id": "edge9", "action": 8},
    "safety_result": true,
    "deadline_met": true
  }
}
```

---

## 7. Cloud5 Storage — Verified Files

| Filename | Size | Timestamp | Source Tier |
|----------|------|-----------|-------------|
| test-1793359530003.jpg | 173,615 bytes | Oct 30 11:25 | Cloud (via port 5001) |
| test-1793355626737.jpg | 173,615 bytes | Oct 30 10:20 | Edge |
| test-1793355377833.jpg | 173,615 bytes | Oct 30 10:16 | Edge |
| test-1793355359241.jpg | 173,615 bytes | Oct 30 10:15 | Edge |
| plane-1791187829312.jpg | 243,970 bytes | Oct 5 08:10 | UE test |
| plane-*.jpg (multiple) | 38,494 bytes | Sep 30 | UE tests |

**Storage Location**: Inside Cloud5 Docker container at `/app/uploads/`
**Storage Verification**: `docker exec cloud-storage ls -lt /app/uploads/`

---

## 8. Open5GS 5G Core Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| gnb | 1 | gNodeB connected |
| ran_ue | 1 | Active UE registered |
| amf_session | 2 | AMF sessions |
| reginitreq | 6 | Initial registration requests |
| reginitsucc | 5 | Successful registrations |
| paging5greq | 171 | Paging procedures |
| paging5gsucc | 3 | Successful paging |
| regmobreq | 60 | Mobility requests |
| regmobsucc | 60 | Successful mobility |
| authreq | 5 | Authentication requests |
| authreject | 0 | Authentication rejections |

**18 Open5GS services active**: amf, upf, smf, nrf, udm, udr, hss, ausf, bsf, pcf, pcrf, scp, sepp, sgwc, sgwu, mme, nssf, webui
