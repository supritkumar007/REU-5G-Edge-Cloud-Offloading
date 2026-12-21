# REU Project: Intelligent Task Offloading in 5G-Enabled Edge-Cloud Continuum

## 1. Project Overview

### What is this Project?
The REU (Research Experience for Undergraduates) project implements a **predictive, topology-aware, adaptive task offloading framework** for a 5G-enabled edge-cloud continuum. It dynamically decides where to execute computational tasks (Local, Edge, or Cloud) based on real-time and predicted resource conditions, network topology, and task requirements.

### What It Does
The system automatically offloads computational tasks (image classification workloads) to the optimal execution tier:
- **Local**: Execute on the CoreEdge VM itself using a trained PyTorch CNN
- **Edge**: Offload to one of 10 Kubernetes-managed edge nodes selected by PPO
- **Cloud**: Offload to Cloud5 VM for heavy computation

**Mandatory requirement**: The original input image is ALWAYS stored in Cloud5 storage, regardless of the execution tier.

### Objective
Minimize end-to-end task execution latency, deadline violations, energy consumption, unnecessary cloud utilization, and resource wastage. Improve resource utilization, task completion rate, deadline satisfaction, scheduling efficiency, and adaptability to dynamic workloads.

---

## 2. Literature Survey — Related Work Analysis

The project directory contains `Litrature survey/` with 10 research papers. Below is a comprehensive comparison of each paper against the REU implementation:

| Paper/File | Year | Method/Approach | Key Contribution | Simulation/Testbed | Limitation | REU Improvement |
|------------|------|-----------------|------------------|-------------------|------------|-----------------|
| **REU2024-Deep Reinforcement Learning techniques.pdf** | 2024 | RL for IoT task offloading | RL-based offloading for energy-efficient MEC | Simulation (NS-3/MATLAB) | No real 5G integration, no mandatory cloud storage, no actual image classification | Real srsRAN+Open5GS+Kubernetes testbed, actual image classification, mandatory Cloud5 storage |
| **REU2024-Offloading Strategy Based on Graph.pdf** | 2024 | M-GNRL (Graph Neural Reinforcement Learning) | GNN + DRL hierarchical mechanism for MEC offloading | Simulation | Graph abstraction only, no real topology measurements, no actual Edge/Cloud execution | Real RTT-based kNN topology graph with self-loops, actual Edge pods, real Cloud5 VM |
| **REU2025-A Deep Reinforcement Learning.pdf** | 2025 | TPTDTO (Task-Priority-Transformer + PPO) | Transformer + PPO for dependent task offloading | Simulation | PPO without action masking, no safety layer, no tier-only MILP, simulated workloads | MaskablePPO with action masking, Safety layer with fallback, multi-objective MILP tier selection, real testbed metrics |
| **REU2025-Computation Offloading and Resource.pdf** | 2025 | P-DQN (Parameterized DQN) | DQN for vehicular MEC offloading + resource allocation | Simulation | DQN (not PPO), no GRU/GAT prediction, no Cloud5 storage, simulated IoV | GRU + GAT prediction, mandatory Cloud5 storage, real image classification at all tiers |
| **REU2025-Graph_Neural_Network.pdf** | 2025 | GNN-based offloading | Scalable GNN for vehicular networks | Simulation | Fixed-size input, no real-time RTT topology, no actual Edge nodes | Real-time RTT-based kNN graph with self-loops, 10 actual Edge Kubernetes pods |
| **REU2025-Multi objective reinforcement.pdf** | 2025 | K-D3QN (Satellite Edge Computing) | Multi-objective RL (latency, resource utilization, load balancing) | Satellite simulation | Satellite context, no Edge/Cloud tiers, no actual image classification | Local/Edge/Cloud tiers, real image classification, Cloud5 storage, GRU/GAT prediction |
| **REU2026-Adaptive and intelligent.pdf** | 2026 | AICDQN (GRU-LSTM + D4QN) | GRU-LSTM workload prediction + D4QN offloading | Simulation | Simulated GRU-LSTM, no actual GAT topology, no mandatory Cloud5 storage | Real GRU checkpoint + real GAT checkpoint, mandatory Cloud5 storage, real testbed |
| **REU2026-An adaptive deep reinforcement.pdf** | 2026 | BRL-STOA (Broad RL + State transition) | BLS-assisted Q-value approximation for MEC offloading | Simulation | No GRU/GAT, no real topology, simulated metrics | Actual GRU/GAT checkpoints, measured RTT topology, real Edge/Cloud metrics |
| **REU2026-EdgeAutoOffloadAI.pdf** | 2026 | EdgeAutoOffloadAI (PPO + Transformer) | PPO + Transformer + Jain's fairness + CVaR | NS-3 simulation | NS-3 simulated network, no real Edge pods, no Cloud5 storage | Real Kubernetes Edge pods, real Cloud5 VM, mandatory Cloud5 storage |
| **REU2026-Towards intelligent edge computing.pdf** | 2026 | PPO scheduler (PEaaS) | PPO with action masking for Edge/Cloud tier selection | Python simulator (RegionalEdgeSimPy) | Simulated PEaaS tier, no real 5G RAN, no actual image classification | Real srsRAN + Open5GS, actual UE registration, real image classification |

### Summary: REU vs Literature Survey

| Aspect | Literature Survey Papers (Average) | REU Project Implementation |
|--------|-----------------------------------|---------------------------|
| **Testbed Type** | 10/10 are Simulations (NS-3, MATLAB, Python) | **Real 5G Testbed** (srsRAN + Open5GS + Kubernetes + Cloud5 VM) |
| **5G RAN Integration** | None (simulated radio) | **Real** (srsRAN + USRP B210 + Open5GS core) |
| **UE Connectivity** | Not tested | **Verified** (UE registered, ran_ue=1, amf_session=2) |
| **Image Classification** | Not performed | **Real** at Local, Edge, and Cloud tiers |
| **Cloud5 Storage** | None / Simulation | **Mandatory** — original image stored for ALL tiers |
| **GRU Prediction** | Simulated / Theoretical | **Real checkpoint**, trained and loaded |
| **GAT Topology** | Identity / Simulated graph | **Real RTT-based kNN** with self-loops |
| **MILP Tier Selection** | Greedy / Heuristic | **Multi-objective MILP** (HiGHS solver) |
| **PPO Edge Selection** | DQN / PPO without masking | **MaskablePPO** with action masking |
| **Safety Layer** | Not implemented | **Safety layer** with feasibility checks + fallback |
| **Decision Overhead** | Not measured | **Measured** per stage (GRU, GAT, MILP, PPO, Safety) |

---

## 3. Architecture

### System Topology
```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           HOST UBUNTU 22.04                                 │
│                              │                                              │
│                              │ srsRAN / 5G RAN                               │
│                              ▼                                              │
│                    ┌─────────────────────┐                                 │
│                    │    VMware           │                                 │
│                    └──────────┬──────────┘                                 │
│                               │                                           │
│              ┌────────────────┴────────────────┐                          │
│              ▼                                 ▼                          │
│      ┌───────────────┐                 ┌───────────────┐                 │
│      │  COREEDGE VM  │                 │   CLOUD5 VM   │                 │
│      │               │                 │               │                 │
│      │ • Open5GS     │                 │ • Docker      │                 │
│      │ • Kubernetes  │                 │   Cloud       │                 │
│      │ • Edge Pods   │                 │   Server      │                 │
│      │ • REU Scheduler│                │ • Storage     │                 │
│      │ • GRU/GAT/MLP │                 │ • Inference   │                 │
│      │ • PPO/Safety  │                 │               │                 │
│      │ • Local CNN   │                 │               │                 │
│      └───────────────┘                 └───────────────┘                 │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Network:**
- Host → CoreEdge: 172.16.23.1 → 172.16.23.129 (vmnet8)
- CoreEdge → Cloud5: 172.16.23.129 → 172.16.23.142
- Cloud5 Storage: 172.16.23.142:8080/data
- Cloud5 Inference: 172.16.23.142:8000/predict
- Open5GS Metrics: 172.16.23.129:9090/metrics

### Decision Pipeline
```
Task Arrival (HTTP POST /predict with image)
     │
     ▼
┌─────────────────┐
│  Monitoring     │ ← Collects: Edge CPU/mem/queue/bandwidth/RTT, Cloud metrics, RAN metrics
└────────┬────────┘
          │
      ┌───┴───┐
      ▼       ▼
┌───────┐ ┌───────┐
│  GRU  │ │ GAT   │  ← Predictive workload + Topology-aware representations
└───┬───┘ └───┬───┘
    │         │
    └───┬─────┘
        ▼
┌─────────────────┐
│     MILP        │ ← Tier selection (Local/Edge/Cloud, exactly one)
└────────┬────────┘
          │
      ┌───┴───┐
      ▼       ▼
Local    Edge ──► PPO ──► Safety ──► Execution
          │                  │
          ▼                  ▼
       Cloud           Local/Cloud fallback

After execution: Upload original image to Cloud5 storage (ALL tiers)
Return: Classification result + storage status + decision metadata
```

---

## 4. Key Components

| Component | Technology | Responsibility | Location |
|-----------|-----------|----------------|----------|
| Workload Prediction | GRU (PyTorch) | Predict future Edge workload/resource conditions | CoreEdge VM |
| Topology Awareness | GAT (PyTorch) | Learn Edge node relationships from RTT topology | CoreEdge VM |
| Tier Selection | Multi-objective MILP (Pyomo/HiGHS) | Select Local, Edge, or Cloud tier | CoreEdge VM |
| Edge Scheduling | PPO (MaskablePPO, sb3-contrib) | Select Edge node when MILP chooses Edge | CoreEdge VM |
| Safety Layer | Rule-based with fallback | Validate destination, reject infeasible, fallback | CoreEdge VM |
| Local Classification | PyTorch CNN | Actual image classification on CoreEdge | CoreEdge VM |
| Edge Classification | TensorFlow CNN (FastAPI) | Image classification on Edge pods | Kubernetes |
| Cloud Classification | TensorFlow CNN (FastAPI) | Image classification on Cloud5 | Cloud5 VM |
| Cloud Storage | Docker container | Store original images (mandatory, all tiers) | Cloud5 VM:8080 |
| Monitoring | UnifiedMonitor (psutil/requests) | Collect real metrics from all tiers | CoreEdge VM |
| API | FastAPI (uvicorn) | Task submission endpoint | CoreEdge VM:30084 (K8s), 5001 (local) |

---

## 5. Processing Flow

1. **Task Arrival**: HTTP POST /predict with image file
2. **Monitoring**: UnifiedMonitor collects Local, Edge, Cloud, RAN metrics
3. **GRU Prediction**: Predicts future Edge workload/resource conditions per node
4. **GAT Representation**: Generates topology-aware Edge node embeddings and suitability scores
5. **MILP Tier Selection**: Selects exactly one tier (Local/Edge/Cloud) via multi-objective optimization
6. **PPO Edge Selection**: If Edge selected, PPO chooses the Edge node (action-masked)
7. **Safety Validation**: Validates the selected destination; rejects infeasible, falls back
8. **Execution**: Image classification at the selected tier
9. **Cloud Storage**: Original image uploaded to Cloud5 storage (mandatory, all tiers)
10. **Response**: Classification result, tier, node, latency, storage status, decision metadata

---

## 6. Expected Outcomes

1. **Reduced Latency**: Intelligent offloading reduces end-to-end latency vs. static policies
2. **Deadline Compliance**: Hard deadline guarantees via MILP feasibility constraints
3. **Resource Efficiency**: Optimal resource utilization across tiers
4. **Scalability**: Supports 10 edge nodes, extensible to more
5. **Adaptability**: GRU predictions adapt to workload dynamics; GAT adapts to topology changes
6. **Mandatory Cloud Storage**: Every input image stored in Cloud5 regardless of execution tier

---

## 7. Differentiation from Existing Works

| Aspect | Traditional Approaches | Literature Survey Papers | REU Project |
|--------|------------------------|-------------------------|-------------|
| **Decision Logic** | Heuristic/Rule-based | RL/DRL/GNN | Hierarchical: GRU→GAT→MILP→PPO→Safety |
| **Prediction** | Current state only | Simulated GRU-LSTM | **Real GRU checkpoint** with validation blending |
| **Topology Awareness** | None/Static | Identity/Simulated graph | **Real RTT-based kNN** with self-loops |
| **Optimization** | Greedy/Heuristic | DQN/PPO without MILP | **Multi-objective MILP** (HiGHS solver) |
| **Edge Selection** | Round-robin/Least-loaded | PPO without masking | **MaskablePPO** with action masking |
| **Safety** | None/Heuristic | Not implemented | **Safety layer** with feasibility checks + fallback |
| **5G Integration** | Simulated | Simulated radio | **Real srsRAN + Open5GS + Kubernetes** |
| **UE Connectivity** | Not tested | Not tested | **Verified** (ran_ue=1, amf_session=2) |
| **Cloud Storage** | Execution-node only | None | **Mandatory Cloud5 storage** for all tiers |
| **Image Classification** | Not performed | Not performed | **Real** at Local, Edge, and Cloud tiers |
| **Decision Overhead** | Not measured | Not measured | **Measured per stage** |

---

## 8. Novelties

1. **Hierarchical Decision Architecture**: GRU → GAT → MILP → PPO → Safety (5-stage pipeline) — each paper in literature uses only 1-2 components; REU integrates all 5
2. **MILP Tier-Only Selection**: MILP selects tier only, PPO selects Edge node — no conflict between tier and node selection
3. **Mandatory Cloud5 Storage**: Original image stored in Cloud5 for ALL execution tiers — no paper in literature implements this
4. **Validation-Blended GRU**: Residual learning with validation-fitted blend weights (α fitted on validation set)
5. **Measured-RTT Topology**: GAT uses real RTT-based kNN graph with self-loops — not identity matrix
6. **Maskable PPO**: Action masking for feasible Edge nodes only — prevents infeasible selections
7. **Periodic Cache**: 5-second GRU/GAT refresh with task-time fallback — reduces inference overhead
8. **Real 5G Testbed**: srsRAN + Open5GS + Kubernetes + real Cloud5 — all literature papers are simulations
9. **UE-Verified End-to-End**: Actual UE registration and image submission tested end-to-end
10. **Per-Stage Overhead Measurement**: GRU, GAT, MILP, PPO, Safety overhead measured separately
11. **Extended Telemetry Collection**: 300s+ duration at configurable intervals for improved GRU training data quality
12. **PPO Entropy Regularization**: Configurable `ent_coef` to prevent action distribution collapse
13. **Edge Compute Capacity Metrics**: Collected from Edge /metrics for MILP tier selection
14. **IPMI/Redfish Energy Monitoring**: Power (Watts) and Energy (Joules) measurement with honest "unavailable" reporting

---

## 9. Workflow

```
1. Task Arrival (HTTP POST /predict with image)
        │
        ▼
2. Monitoring (UnifiedMonitor)
   ├── Edge: 10 pods /metrics
   ├── Cloud: /status + /metrics
   └── RAN: Open5GS /metrics at :9090
        │
        ▼
3. GRU Prediction (checkpoint_loaded)
   Input: 10-step history × 6 features per node
   Output: Predicted next state per edge node
        │
        ▼
4. GAT Topology (checkpoint_loaded)
   Input: Current + Predicted features + RTT kNN graph
   Output: Node embeddings + Suitability scores
        │
        ▼
5. MILP Tier Selection (HiGHS)
   Variables: y_L, y_E, y_C ∈ {0,1}, Σy = 1
   Constraints: Latency ≤ Deadline, Resource feasibility
   Output: Tier decision + Feasible edge set
        │
        ▼
6. PPO Edge Selection (if Edge selected)
   MaskablePPO with action masking
   Input: GAT embeddings + node features
   Output: Selected edge node
        │
        ▼
7. Safety Layer
   Checks: Utilization < 95%, Queue < 85%, Bandwidth > 0, Deadline met
   Fallback: Next feasible edge → Cloud → Infeasible
        │
        ▼
8. Execution
   Local: PyTorch CNN image classification
   Edge: POST /predict to selected pod
   Cloud: POST /predict to Cloud5
        │
        ▼
9. Cloud Storage (MANDATORY)
   Upload original image to http://172.16.23.142:8080/data
   Associate with task ID, tier, edge node, metrics
        │
        ▼
10. Response
    Classification result + storage status + decision metadata + overheads
```

---

## 10. Tools & Technologies

| Category | Technology | Version/Details |
|----------|------------|-----------------|
| **OS** | Ubuntu 22.04 | CoreEdge VM, Cloud5 VM |
| **5G Core** | Open5GS | 18 services active (amf, upf, smf, nrf, udm, udr, hss, ausf, bsf, pcf, pcrf, scp, sepp, sgwc, sgwu, mme, nssf, webui) |
| **RAN** | srsRAN | gNB on 172.16.23.1:38412 (SCTP), USRP B210 |
| **Container Orchestration** | Kubernetes (MicroK8s) | 10 edge pods, 1 scheduler |
| **Container Runtime** | containerd | |
| **ML Framework** | PyTorch | 2.9.1+cpu |
| **RL Library** | Stable-Baselines3 + sb3-contrib | 2.9.0 |
| **Optimization** | Pyomo + HiGHS/CBC | |
| **API Framework** | FastAPI + Uvicorn | Port 30084 (scheduler NodePort), 5001 (container) |
| **Edge Runtime** | FastAPI + TensorFlow | Ports 30081-30091 |
| **Cloud Runtime** | FastAPI + TensorFlow | Port 8000 (inference), 8080 (storage) |
| **Monitoring** | psutil, requests | Open5GS /metrics at :9090, Energy: RAPL/IPMI/Redfish/CPU-model |
| **Storage** | Docker volume | Cloud storage at :8080/data |
| **Telemetry** | Extended collection (300s+ duration) | prediction/extended_telemetry.py |

### Key Parameters
| Parameter | Value |
|-----------|-------|
| Edge Nodes | 10 (ports 30081-30091) |
| Scheduler Port | 30084 (NodePort), 5001 (container) |
| Cloud Inference | 172.16.23.142:8000/predict |
| Cloud Storage | 172.16.23.142:8080/data |
| GRU Window | 10 steps |
| GRU Features | 6 (util, mem, queue, bw, resource, workload) |
| GAT Topology | RTT kNN (k=2) + self-loops |
| PPO Algorithm | MaskablePPO (sb3-contrib) |
| MILP Solver | HiGHS (primary), CBC (fallback) |
| Cache Refresh | 5 seconds |
| Deadline Default | 1000ms |
| Local Classifier | PyTorch CNN, 10 classes (CIFAR-10 labels) |
| PPO Entropy Coefficient | 0.01 (configurable) |
| Extended Telemetry Duration | 300s default, configurable |
| Extended Telemetry Interval | 5s default, configurable |
| Energy Monitor Methods | IPMI (ipmitool), Redfish REST API |

---

## 11. Key Configuration Files

| File | Purpose |
|------|---------|
| `config/testbed.yaml` | **Master configuration**: All IPs, ports, model paths, timeouts |
| `config/edge_latency_calibration.yaml` | Per-edge measured latency calibration |
| `REU_PPO/scheduler-deployment.yaml` | K8s Deployment for scheduler |
| `REU_PPO/scheduler-service.yaml` | K8s Service (NodePort 30084) |
| `edgenode_deployment/edge-deployments.yaml` | 10 Edge Deployments + Services |
| `REU_PPO/requirements-scheduler.txt` | Scheduler dependencies |
| `REU_GRU_GAT_MILP/requirements.txt` | Core ML dependencies |
| `execution/train_local_classifier.py` | Local CNN classifier training |

---

## 12. Known Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Cloud5 Docker containers verified reachable | Cloud tier available on ports 8000/8080 | May need restart if containers stop |
| Cloud5 SSH access not available | Cannot restart Cloud5 services remotely | Requires physical/cloud console access |
| GRU test RMSE > persistence | Limited predictive benefit | Need longer/more varied telemetry |
| PPO action distribution can collapse | May select single node repeatedly | Need entropy regularization, diverse training |
| No compute capacity metric from Edge | Edge capacity unknown to MILP | Add cAdvisor/Prometheus |
| No energy measurement | Proxy only | Add power meter (IPMI/Redfish) |
| Short telemetry window | Limited training data | Need longer collection with load variation |
