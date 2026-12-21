# REU Project: Implementation Details

## 1. Models & Mathematical Formulations

### 1.1 GRU Predictor (Next-State Prediction)

#### Architecture
```
Input: X ∈ ℝ^(batch × window × 6)  # 6 features × 10-step window
GRU: 1 layer, hidden_size=32
Output: ŷ ∈ ℝ^(batch × 6)  # Next-step prediction
Prediction: ŷ = x_last + α ⊙ Δ  # Residual with validation-blended weights
```

#### Features (per node, per timestep)
| Index | Feature | Range | Source |
|-------|---------|-------|--------|
| 0 | CPU Utilization | [0,1] | Edge /metrics (measured) |
| 1 | Memory Utilization | [0,1] | Edge /metrics (measured) |
| 2 | Queue Length | [0,∞) | Edge /metrics (measured/estimated) |
| 3 | Bandwidth (Mbps) | [0,∞) | Edge /metrics (derived from byte counters) |
| 4 | Resource State | [0,1] | Derived (mean of CPU + memory) |
| 5 | Workload State | [0,∞) | Active requests (measured) |

#### Training
- **Loss**: MSE(ŷ, y_true)
- **Optimizer**: AdamW (lr=1e-3, weight_decay=1e-4)
- **Split**: Chronological 70/15/15 (train/validation/test)
- **Baseline**: Persistence (ŷ = x_last)
- **Blend Weights**: α fitted on validation set only, clipped to [0,1]

#### Checkpoint Contents
```python
{
    "state_dict": model.state_dict(),
    "normalizer_mean": mean[6],
    "normalizer_std": std[6],
    "blend_weights": α[6],
    "feature_names": [...],
    "window_size": 10,
    "metrics": {...}
}
```

#### Status
- Checkpoint: `models/gru/gru_checkpoint.pt` — trained and loaded
- Validation RMSE: 0.0799 vs persistence 0.0914 (GRU better on val)
- Test RMSE: 0.0805 vs persistence 0.0691 (persistence better on test)
- **GRU predictions influence MILP tier selection via predicted edge node states**

---

### 1.2 GAT Topology Encoder

#### Graph Construction
- **Nodes**: 10 Edge nodes
- **Edges**: k-NN (k=2) on measured RTT + self-loops (A_ii = 1.0)
- **Adjacency**: A_ij = 1/(1 + |RTT_i - RTT_j|) for k-NN neighbors, 0 otherwise
- **Topology Status**: `measured_rtt_knn_2_self_loops` (when RTT measured)

#### Node Features (10-dim)
| Dim | Feature | Source |
|-----|---------|--------|
| 0 | Current Utilization | Edge /metrics |
| 1 | Current Memory | Edge /metrics |
| 2 | Current Queue | Edge /metrics |
| 3 | Current Bandwidth | Edge /metrics (/100) |
| 4 | Current Resource State | Derived |
| 5 | Predicted Utilization | GRU |
| 6 | Predicted Memory | GRU |
| 7 | Predicted Queue | GRU |
| 8 | Predicted Bandwidth | GRU (/100) |
| 9 | Current RTT (/100) | Measured HTTP RTT |

#### GAT Architecture
```
h_i^(0) = Linear(x_i)  # 10 → 16
Attention: e_ij = a^T [Wh_i || Wh_j], α_ij = softmax_j(e_ij)
h_i^(l+1) = σ(Σ_j α_ij Wh_j^(L))
Output: suitability = sigmoid(Linear(h_i^(L)))  # 16 → 1
```

#### Training Target
**Suitability Proxy** (current-state resource fitness):
```
cost_i = 0.40·util + 0.25·mem + 0.15·min(queue/5,1) + 0.10·min(rtt/100,1) + 0.10·resource_state
target_i = 1 - cost_i  # Higher = better
```

#### Training
- **Loss**: MSE + 0.5 × Pairwise Ranking Loss
- **Split**: Chronological 70/15/15
- **Early Stopping**: patience=25

#### Status
- Checkpoint: `models/gat/gat_checkpoint.pt` — trained and loaded
- Test RMSE: 0.0679, Top-1 Agreement: 0.44
- **GAT suitability scores influence MILP edge cost and PPO observation**

**GAT Suitability from UE Test 2**: edge1=0.755, edge2=0.815, edge3=0.858, edge4=0.815, edge5=0.863, edge6=0.863, edge7=0.870, edge8=0.870, edge9=0.863, edge10=0.902

---

### 1.3 MILP Tier Selection (TierMILP)

#### Decision Variables
```
y_L, y_E, y_C ∈ {0,1}  # Local, Edge, Cloud
y_L + y_E + y_C = 1     # Exactly one tier
```

**Architectural constraint**: MILP selects tier ONLY. It does NOT select an individual Edge node. When Edge is selected, PPO performs the Edge node selection.

#### Latency Models

**Local**:
```
L_local = data_mb × 0.08 + task_flops / (CPU_cores × (1-util) × 1e9)
```

**Edge** (with calibration):
```
If calibrated:
    inference = (cal_ms - 40ms) / 1000
    bandwidth = cal_payload_mb × 8 / ((cal_ms - 40)/1000)
    upload = data_mb × 8 / bandwidth
    latency = inference + upload
Else:
    L = data×8/bandwidth + FLOPS/(capacity×avail) + RTT
```

**Cloud** (with calibration):
```
Same as Edge, using Cloud calibration (69ms @ 0.0367MB)
```

#### Feasibility Constraints
```
Local:   L_local ≤ deadline
Edge:    L_edge ≤ deadline ∧ util<0.95 ∧ mem<0.95 ∧ queue<0.85 ∧ capacity>0 ∧ available
Cloud:   L_cloud ≤ deadline ∧ available
```

#### Objective
```
Minimize: C_local·y_L + C_edge·y_E + C_cloud·y_C
C_tier = latency + 0.25·queue + 0.20·util + 0.15·cost + 0.10·(1-suitability) [edge only]
```

#### Solver
- Primary: HiGHS (via Pyomo)
- Fallback: CBC
- Fallback: Greedy min-cost

#### Status
- Tier-only MILP, HiGHS/CBC solver
- Distinguishes solver result from heuristic fallback
- Returns feasible Edge node set for PPO

**MILP Decisions from UE Tests:**
- Test 1 (Cloud): local=0.514, edge=0.661, cloud=0.460 → selected **cloud**
- Test 2 (Edge): local=0.505, edge=0.289, cloud=null → selected **edge**

---

### 1.4 PPO Edge Selector (MaskablePPO)

#### Observation Space (303-dim)
```
Per node (10 nodes × 30 features):
  Current: [util, mem, queue, bw/100, rtt/100, active/10, avail] = 7
  Predicted: [util, mem, queue, bw/100, rtt/100, resource, workload] = 7
  GAT Embedding: 16-dim
  = 30 per node × 10 = 300
Task: [FLOPS/1e9, data_mb, deadline/1000] = 3
Total: 303
```

#### Action Space
```
Discrete(10)  # One action per Edge node (edge1 through edge10)
```

#### Action Masking
```
mask[i] = feasible_edge_nodes[i]  # Only feasible edges selectable
```

#### Reward
```
cost = latency/deadline + 0.2·energy_proxy + 0.1·(1-suitability)
energy_proxy = 0.7×util + 0.3×memory
reward = -cost  (if feasible) else -10.0
```

#### Training
- **Algorithm**: MaskablePPO (sb3-contrib)
- **Timesteps**: 5,000 (configurable)
- **Policy**: MlpPolicy
- **Env**: Custom Gym (EdgeNodeSchedulingEnv)
- **Split**: Chronological 70/30 train/test

#### Status
- Checkpoint: `models/ppo/ppo_policy.zip` — trained and loaded
- PPO invoked ONLY when MILP selects Edge tier
- PPO does NOT override MILP tier decision

**PPO from UE Test 2**: Action 8 → edge9, feasible_mask=[true×10], oracle_ratio=0.9998

---

### 1.5 Safety Layer

#### Feasibility Checks
```python
def check(candidate, deadline_s, task_data_mb):
    if not candidate: return False, "missing_candidate"
    if not candidate.availability: return False, "service_unavailable"
    if candidate.utilization >= 0.95: return False, "utilization_limit"
    if candidate.queue >= 0.85: return False, "queue_limit"
    if candidate.bandwidth_mbps <= 0 and not has_calibration: return False, "bandwidth_unavailable"
    if candidate.capacity <= 0: return False, "capacity_unavailable"
    if estimated_latency > deadline_s: return False, "deadline_violation"
    return True, "feasible"
```

#### Fallback Chain
```
PPO selection fails → Safety.fallback() over feasible Edge nodes →
Cloud (if available) → Infeasible (all tiers rejected)
```

**The safety layer never silently overrides the tier decision without logging the reason.**

**Safety from UE Tests**: safety_result=true for both cloud and edge tiers, fallback=null

---

## 2. Local Image Classifier

### Architecture
- **Model**: PyTorch CNN (_LocalCNN)
- **Input**: 32×32×3 RGB image
- **Layers**: 3× Conv2d+ReLU+MaxPool, 2× Linear+Dropout+ReLU
- **Output**: 10 classes (CIFAR-10 labels)
- **Classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

### Training
- **Data**: Synthetic CIFAR-10-style data with distinct per-class color/pattern
- **Split**: 80/20 train/test with shuffling
- **Optimizer**: Adam (lr=1e-3)
- **Epochs**: 40
- **Test Accuracy**: 1.0 (on synthetic test set)

### Checkpoint
- Path: `models/local/local_classifier.pt`
- Contains: state_dict, classes, num_classes, accuracy, trained_at_unix

### Training Script
```
python -m execution.train_local_classifier
```

---

## 3. Cloud5 Storage Integration

### CloudStorageClient
- **URL**: http://172.16.23.142:8080/data
- **Method**: POST multipart/form-data with image file + metadata
- **Idempotency**: Stable task ID derived from SHA-256 of image content
- **Retry**: Configurable retries (default: 2 attempts, 5s timeout, 0.5s delay)
- **Verification**: GET endpoint to verify stored image

### Metadata Stored
- task_id, filename, timestamp, tier, edge_node, classification_result, execution_metrics, image_size_bytes, image_sha256

### Upload Behavior
- Uploaded after classification for ALL tiers (Local, Edge, Cloud)
- If upload fails, API reports storage_status="failed" with error details
- Does NOT claim success if storage fails
- Skipped in simulation mode

### Cloud5 Verification (SSH to Cloud5 VM)
```
SSH: Use the credentials supplied by the testbed administrator.
Docker containers: cloud-node (8000), cloud-storage (8080) — both running
Storage directory: /app/uploads/ inside cloud-storage container
Uploaded files verified: test-1793359530003.jpg, test-1793355626737.jpg, etc.
```

---

## 4. Extended Telemetry Collection (GRU Data Quality Improvement)

To address the limitation of short telemetry windows, the project now includes extended telemetry collection:

### `prediction/extended_telemetry.py`
- **Duration**: Configurable collection duration (default: 300 seconds / 5 minutes)
- **Interval**: Configurable polling interval (default: 5 seconds)
- **Output**: `data/telemetry/extended_edge_history.json`
- **Purpose**: Produces longer, more varied telemetry windows for GRU training
- **Collects**: utilization, memory_utilization, queue, resource_state, workload_state, compute_capacity per Edge node
- **Source**: Live Edge /metrics endpoints (measured, not simulated)

### Usage
```bash
# Collect 5 minutes of telemetry at 5-second intervals
python -m prediction.extended_telemetry --duration 300 --interval 5

# Collect 1 hour of telemetry at 10-second intervals
python -m prediction.extended_telemetry --duration 3600 --interval 10
```

---

## 5. Energy Measurement (Software-Based — No Hardware Required)

To address the limitation of no energy meter hardware, the project now includes a software-based energy monitor:

### `monitoring/energy_monitor.py`
- **Detection priority**:
  1. **RAPL** (`/sys/class/powercap/`) — reads CPU energy counters from Linux sysfs, no external hardware required (most accurate if available)
  2. **IPMI** (`ipmitool sdr type power`) — hardware BMC power readings (if available)
  3. **Redfish** REST API — hardware BMC power readings via REST (if available)
  4. **CPU utilization model** — estimates power from `psutil` CPU utilization + `cpufreq` sysfs using a cubic model:
     `P = P_idle + (P_max - P_idle) × (utilization ^ exponent) × freq_factor`
     Clearly marked as `estimated:cpu_utilization_cubic_model` — **never presented as a hardware measurement**
- **Output**: Power in Watts, Energy in Joules (derived = Power × Time)
- **Behavior**: If no method is available, reports `None` with source `unavailable` — never fabricates values
- **Integration**: Can be called per-task to measure energy consumption of execution

### Detection Results on This Testbed (VM)
| Method | Available | Source |
|--------|-----------|--------|
| RAPL (`/sys/class/powercap/`) | ❌ No | No powercap sysfs directory |
| IPMI (`ipmitool`) | ❌ No | ipmitool not installed / no BMC |
| Redfish REST | ❌ No | No Redfish endpoint configured |
| CPU utilization model | ✅ Yes | `estimated:cpu_utilization_cubic_model` |

### Sample Output (VM, no hardware meter)
```json
{
  "value": 17.072,
  "unit": "watts",
  "source": "estimated:cpu_utilization_cubic_model",
  "method": "cpu_model",
  "utilization": 0.357,
  "frequency_hz": 3187200000.0,
  "idle_power_w": 15.0,
  "max_power_w": 65.0,
  "note": "Software estimate, not hardware measurement"
}
```

### Usage
```python
from monitoring.energy_monitor import get_energy_monitor

monitor = get_energy_monitor()
print(monitor.get_method_info())          # Show detection info
power = monitor.read_power_watts()        # Instantaneous Watts
energy = monitor.read_energy_joules(5.0)  # Energy over 5 seconds
```

### Model Parameters (configurable)
| Parameter | Default | Description |
|-----------|---------|-------------|
| `idle_power_w` | 15.0 W | CPU idle power estimate |
| `max_power_w` | 65.0 W | CPU max power estimate |
| `power_exponent` | 3.0 | Cubic exponent for dynamic power model |

---

## 6. PPO Entropy Regularization

---

## 6. PPO Entropy Regularization

To address PPO action distribution collapse, the PPO training now includes explicit entropy regularization:

### `scheduling/ppo_training.py`
- **`ent_coef`**: Configurable entropy coefficient (default: 0.01)
- **Purpose**: Encourages the policy to maintain a diverse action distribution rather than collapsing onto a single Edge node
- **Higher `ent_coef`**: More exploration entropy, slower convergence
- **Lower `ent_coef`**: Faster convergence, risk of action collapse

### Usage
```bash
python -m scheduling.ppo_training --ent-coef 0.01
```

---

## 7. Edge Compute Capacity Metrics

The UnifiedMonitor now collects `compute_capacity` from Edge node /metrics endpoints:

- **Field**: `compute_capacity` (float, CPU cores from Edge metrics)
- **Source**: `measured:metrics` from Edge `instance.get("compute_capacity", instance.get("cpu_cores", 1.0))`
- **Fallback**: Defaults to 1.0 if not exposed by Edge metrics
- **Impact**: MILP can now use actual Edge compute capacity for tier selection decisions

---

## 8. API Endpoints (REU Scheduler)

### POST /predict
Accepts multipart image upload. Returns:
- task_id, final_tier, final_edge_node, classification, latency_ms
- storage_status, storage_id, storage_upload_latency_ms
- decision_overhead_ms
- Full decision record with all pipeline stages

### GET /health
Returns scheduler status, backend count, edge/cloud availability, RAN state, model status, cache age.

### GET /models
Returns checkpoint load status for GRU, GAT, PPO.

### GET /decision
Returns last decision record.

### GET /state
Returns full UnifiedMonitor state.

---

## 5. Deployment Status

| Component | Image | Status | Replicas |
|-----------|-------|--------|----------|
| Scheduler (K8s port 30084) | `supritkumar17/reu-decision-scheduler:1.3.0` | Running | 1/1 |
| Scheduler (local port 5001) | Updated code with Cloud5 IP 172.16.23.142 | Running | 1 |
| Edge 1-10 | `supritkumar17/reu-edge-inference:1.0.0` | Running | 10/10 |
| Open5GS | 18 services | Active | - |
| srsRAN gNB | Connected | SCTP ESTABLISHED | 1 |
| Cloud5 cloud-node | Docker | Running on port 8000 | - |
| Cloud5 cloud-storage | Docker | Running on port 8080 | - |

### Network Topology
| Component | IP | Port | Protocol |
|-----------|-----|------|----------|
| CoreEdge VM | 172.16.23.129 | - | - |
| Scheduler | 172.16.23.129 | 30084 (NodePort), 5001 (local) | HTTP |
| Edge 1-10 | 172.16.23.129 | 30081-30091 | HTTP |
| Cloud5 Inference | 172.16.23.142 | 8000 | HTTP |
| Cloud5 Storage | 172.16.23.142 | 8080 | HTTP |
| Open5GS AMF | 172.16.23.129 | 38412 (SCTP) | NGAP |
| Open5GS Metrics | 172.16.23.129 | 9090 | Prometheus |

---

## 6. Running the Project

### 6.1 Prerequisites
```bash
# Activate virtualenv
source /home/coreedge/Desktop/venv/bin/activate

# Verify dependencies
python -c "import torch, pyomo, fastapi, requests, psutil, yaml, numpy"
```

### 6.2 Running the Scheduler (Local Development)
```bash
cd /home/coreedge/Desktop/REU_Project/REU_PPO
source /home/coreedge/Desktop/venv/bin/activate
python reu_scheduler.py
# Server starts on 0.0.0.0:5001
```

### 6.3 Deploying to Kubernetes
```bash
# Edge nodes
cd /home/coreedge/Desktop/REU_Project/edgenode_deployment
microk8s kubectl apply -f edge-deployments.yaml

# Scheduler
cd /home/coreedge/Desktop/REU_Project/REU_PPO
microk8s kubectl apply -f scheduler-deployment.yaml
microk8s kubectl apply -f scheduler-service.yaml
```

### 6.4 Running Tests
```bash
cd /home/coreedge/Desktop/REU_Project
source /home/coreedge/Desktop/venv/bin/activate
python -m unittest discover -s tests -v
```

### 6.5 Training Models
```bash
# Collect fresh telemetry
python -m prediction.collect_training_data

# Train all models (GRU → GAT → PPO)
python -m evaluation.train_reu_models --collect --ppo-timesteps 5000

# Train local classifier only
python -m execution.train_local_classifier
```

### 6.6 Connectivity Check
```bash
python -m evaluation.connectivity_probe
cat evaluation/connectivity_latest.json
```

---

## 7. Services to Keep Running

| Service | Command | Check |
|---------|---------|-------|
| Open5GS (18 services) | `systemctl status open5gs-*` | All active |
| MicroK8s | `microk8s status --wait-ready` | `microk8s kubectl get nodes` |
| Scheduler | `microk8s kubectl get deployment scheduler` | ready=1/1 |
| Edge Pods | `microk8s kubectl get pods -l 'app in (edge-node*)'` | 10/10 Running |
| Scheduler Pod | `microk8s kubectl get pods -l app=scheduler` | 1/1 Running |
| Cloud5 Containers | `docker ps` (on Cloud5 VM) | cloud-node, cloud-storage running |

### Logs to Monitor
```bash
# Scheduler logs
microk8s kubectl logs -l app=scheduler -f

# Edge pod logs
microk8s kubectl logs -l app=edge-node1 -f

# Open5GS AMF logs
journalctl -u open5gs-amfd -f

# Open5GS UPF logs
journalctl -u open5gs-upfd -f

# Cloud5 storage logs (on Cloud5 VM)
docker logs cloud-storage --tail=30
```

---

## 8. Key Metrics

| Metric | Target | Status |
|--------|--------|--------|
| Scheduler uptime | 99.9% | Running |
| Edge availability | 10/10 | 10/10 healthy |
| Cloud availability | 100% | Cloud5 verified reachable |
| Decision latency | <100ms | ~12-50ms (varies by tier) |
| Refresh overhead | <500ms | ~200ms |
| GRU test RMSE | < persistence | 0.0805 vs 0.0691 (persistence better) |
| GAT top-1 agreement | >0.3 | 0.44 |
| PPO oracle ratio | >0.95 | 1.0 (on test set) |
| Deadline miss rate | 0% | 0% (test and UE) |
| Local classification | Real CNN | Checkpoint loaded, 100% on synthetic test |
| Cloud5 storage | All tiers | Integrated, uploads verified in /app/uploads/ |
| UE registration | ran_ue ≥ 1 | ran_ue=1 verified |
| Storage files | /app/uploads/ | Multiple .jpg files verified |

---

## 9. Known Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Cloud5 Docker containers verified reachable | Cloud tier operational | Monitor for container restarts |
| Cloud5 SSH access unavailable | Cannot restart Cloud5 services remotely | Requires physical/cloud console access |
| GRU test RMSE > persistence | Limited predictive benefit | Need longer, varied-load telemetry |
| PPO action distribution may collapse | May favor single node | More diverse training data needed |
| No Edge compute capacity metric | MILP uses default capacity=1.0 | Add cAdvisor/Prometheus to Edge pods |
| No energy measurement | Proxy only (CPU/memory) | Add IPMI/Redfish power monitoring |
| Short telemetry window (~1 min) | Limited training data | Collect longer with load variation |
| K8s scheduler image 1.3.0 has wrong Cloud5 IP | Cloud tier unavailable via port 30084 | Use port 5001 or redeploy with 1.3.1 |
