# REU End-to-End Testing Guide

**Testbed Configuration:**
- Host Machine: Ubuntu 22.04, srsRAN + USRP B210, IP 172.16.23.1 (vmnet8)
- CoreEdge VM: Ubuntu 22.04, IP 172.16.23.129, Open5GS + MicroK8s
- Cloud5 VM: Ubuntu 22.04, IP 172.16.23.142, Docker containers
- Project Root: /home/coreedge/Desktop/REU_Project
- Virtualenv: /home/coreedge/Desktop/venv

---

## Phase 1: Host Machine

Verify srsRAN, USRP B210, and host-to-CoreEdge connectivity.

```bash
# Check host network interfaces
ip addr show | grep -E 'inet '

# Verify vmnet8 (CoreEdge network) is up
ip addr show vmnet8

# Ping CoreEdge VM
ping -c 3 172.16.23.129

# Ping Cloud5 VM
ping -c 3 172.16.23.142

# Verify srsRAN gNB process
ps aux | grep gnb

# Check gNB log
tail -20 /tmp/gnb.log 2>/dev/null || echo "gnb log not found"

# Verify srsRAN config
cat ~/Desktop/srsRAN_Project/saa/build/apps/gnb/gnb_rf_b200_tdd_n78_20mhz.yml 2>/dev/null || echo "config not found at expected path"
```

Expected: Host can ping both CoreEdge (172.16.23.129) and Cloud5 (172.16.23.142).

**Note**: `172.16.23.129` is the CoreEdge VM's VMware vmnet8 private IP. It is reachable from the host machine but NOT from external networks (e.g., Windows laptop on mobile hotspot). For hotspot testing, see Phase 8 for port forwarding setup.

---

## Phase 1.5: UE Internet Connectivity (Required for UE to reach CoreEdge API)

If your UE shows "5G" but has no internet, the Open5GS UPF needs NAT masquerading configured so UE traffic (subnet `10.45.0.0/16`) can reach the internet through the host's physical interface.

### On CoreEdge VM, run with sudo:

```bash
# 1. Assign gateway IP to ogstun (UE tunnel interface)
sudo ip addr add 10.45.0.1/16 dev ogstun

# 2. Enable IP forwarding
sudo sysctl -w net.ipv4.ip_forward=1
echo "net.ipv4.ip_forward=1" | sudo tee -a /etc/sysctl.conf

# 3. NAT masquerading - UE subnet goes out through host's physical interface (ens33)
sudo iptables -t nat -A POSTROUTING -s 10.45.0.0/16 -o ens33 -j MASQUERADE

# 4. Forward UE traffic both directions
sudo iptables -A FORWARD -i ogstun -o ens33 -j ACCEPT
sudo iptables -A FORWARD -i ens33 -o ogstun -m state --state RELATED,ESTABLISHED -j ACCEPT

# 5. Save iptables rules (optional, for persistence across reboots)
sudo apt-get install -y iptables-persistent
sudo netfilter-persistent save
```

### Verify configuration:

```bash
# Check ogstun has gateway IP
ip addr show ogstun
# Should show: inet 10.45.0.1/16

# Check NAT masquerading rule
sudo iptables -t nat -L POSTROUTING -n -v | grep MASQUERADE
# Should show MASQUERADE for 10.45.0.0/16 via ens33

# Check IP forwarding
cat /proc/sys/net/ipv4/ip_forward
# Should show: 1
```

### From the UE device:

```bash
# Test internet connectivity
ping 8.8.8.8
# Should get replies if UE internet is working

# Test reachability to CoreEdge API
curl -s -m 10 http://172.16.23.129:5001/health
# Should return scheduler health JSON
```

**Root cause:** The UE registers with Open5GS (control plane works → shows "5G") but gets an IP in `10.45.0.0/16`. Without NAT masquerading, the host doesn't know how to route UE packets out to the internet through `ens33`, so data plane fails even though control plane succeeds.

---


## Phase 2: CoreEdge VM

Verify Open5GS, MicroK8s, Edge pods, model services, and FastAPI scheduler.

```bash
# Verify all 18 Open5GS services are running
systemctl list-units --type=service --state=running | grep open5gs

# Check individual Open5GS services
systemctl is-active open5gs-amfd
systemctl is-active open5gs-upfd
systemctl is-active open5gs-smfd
systemctl is-active open5gs-nrfd

# Verify MicroK8s status
microk8s status --wait-ready

# Check Kubernetes nodes
microk8s kubectl get nodes -o wide

# Check all pods
microk8s kubectl get pods -A -o wide

# Check Edge deployments
microk8s kubectl get deployments -l 'app in (edge-node1,edge-node2,edge-node3,edge-node4,edge-node5,edge-node6,edge-node7,edge-node8,edge-node9,edge-node10)'

# Check scheduler deployment
microk8s kubectl get deployment scheduler -o wide

# Check all services
microk8s kubectl get svc -A

# Verify Edge health endpoints (all 10)
for p in 30081 30082 30083 30085 30086 30087 30088 30089 30090 30091; do
  echo -n "Edge port $p: "
  curl -s -o /dev/null -w "%{http_code}" -m 5 http://172.16.23.129:$p/health
  echo ""
done

# Verify Edge /predict endpoint
curl -s -X POST -F "file=@/home/coreedge/Desktop/REU_Project/test.jpg;type=image/jpeg" \
  http://172.16.23.129:30090/predict | python3 -m json.tool | head -20

# Verify Edge /metrics endpoint
curl -s -m 5 http://172.16.23.129:30081/metrics | python3 -m json.tool | head -20

# Verify scheduler API on NodePort 30084
curl -s -m 5 http://172.16.23.129:30084/health | python3 -m json.tool

# Check model status
curl -s -m 5 http://172.16.23.129:30084/models | python3 -m json.tool

# Check scheduler state
curl -s -m 5 http://172.16.23.129:30084/state | python3 -m json.tool | head -40

# Check Open5GS RAN metrics
curl -s -m 5 http://172.16.23.129:9090/metrics | grep -E 'ran_ue|gnb|amf_session'

# Run connectivity probe
cd /home/coreedge/Desktop/REU_Project
source /home/coreedge/Desktop/venv/bin/activate
python -m evaluation.connectivity_probe
```

Expected: All 18 Open5GS services active, MicroK8s running, 10 Edge pods healthy, scheduler responding on port 30084, all models loaded.

---

## Phase 3: Cloud5 VM

Verify Cloud5 VM connectivity, Docker containers, and services.

```bash
# Ping Cloud5 from CoreEdge
ping -c 3 172.16.23.142

# Check Cloud5 ports (from CoreEdge)
nc -z -w 3 172.16.23.142 8000 && echo "Port 8000 open" || echo "Port 8000 closed"
nc -z -w 3 172.16.23.142 8080 && echo "Port 8080 open" || echo "Port 8080 closed"

# If Cloud5 services are not running, you need to start them on Cloud5 VM:
# ssh cloud5@172.16.23.142  (credentials required)
# cd ~/Desktop/REU_Cloud
# docker ps
# docker start cloud-node cloud-storage  (if stopped)

# Verify Cloud5 inference endpoint
curl -s -m 10 -X POST -F "file=@/home/coreedge/Desktop/REU_Project/test.jpg;type=image/jpeg" \
  http://172.16.23.142:8000/predict | python3 -m json.tool

# Verify Cloud5 status endpoint
curl -s -m 5 http://172.16.23.142:8000/status | python3 -m json.tool

# Verify Cloud5 metrics endpoint
curl -s -m 5 http://172.16.23.142:8000/metrics | python3 -m json.tool

# Verify Cloud5 storage endpoint
curl -s -m 10 -X POST -F "file=@/home/coreedge/Desktop/REU_Project/test.jpg;type=image/jpeg" \
  http://172.16.23.142:8080/data | python3 -m json.tool
```

**IMPORTANT:** Cloud5 VM at 172.16.23.142 was pingable but ports 8000/8080 were not responding during the last check. You may need to log into Cloud5 VM and start the Docker containers:

```bash
# On Cloud5 VM (requires SSH access)
docker ps
docker start cloud-node cloud-storage
```

Expected: Cloud5 reachable on ports 8000 (inference) and 8080 (storage), all endpoints return HTTP 200.

---

## Phase 4: Model Testing

Test GRU, GAT, MILP, PPO, and Safety layer independently.

```bash
cd /home/coreedge/Desktop/REU_Project
source /home/coreedge/Desktop/venv/bin/activate

# Test GRU model loading and inference
python3 -c "
from prediction.gru_model import GRUInference
gru = GRUInference('models/gru/gru_checkpoint.pt')
print('GRU status:', gru.status)
pred = gru.predict([[0.3, 0.6, 0.0, 0.2, 0.45, 0.0]] * 10)
print('GRU prediction:', pred)
"

# Test GAT model loading and inference
python3 -c "
from topology.gat_model import GATInference
from topology.topology_builder import build_adjacency
import numpy as np

gat = GATInference('models/gat/gat_checkpoint.pt')
print('GAT status:', gat.status)

nodes = [
    {'id': 'a', 'rtt_ms': 2.0, 'utilization': 0.2, 'queue': 0.0, 'resource_state': 0.3, 'capacity': 1.0},
    {'id': 'b', 'rtt_ms': 8.0, 'utilization': 0.5, 'queue': 0.0, 'resource_state': 0.5, 'capacity': 1.0},
    {'id': 'c', 'rtt_ms': 30.0, 'utilization': 0.7, 'queue': 0.0, 'resource_state': 0.7, 'capacity': 1.0},
]
adjacency, topo_status = build_adjacency(nodes)
print('Topology status:', topo_status)
print('Adjacency diagonal > 0:', np.all(np.diag(adjacency) > 0))
print('Has off-diagonal edges:', np.count_nonzero(adjacency - np.eye(3)) > 0)

features = np.zeros((3, 10), dtype=np.float32)
embeddings, scores, status = gat.represent(features, adjacency)
print('GAT represent status:', status)
print('Embeddings shape:', embeddings.shape)
print('Suitability shape:', scores.shape)
"

# Test PPO model loading
python3 -c "
from scheduling.ppo_scheduler import PPOEdgeScheduler
import numpy as np

ppo = PPOEdgeScheduler('models/ppo/ppo_policy.zip')
print('PPO status:', ppo.status)
if ppo.policy is not None:
    print('Action space size:', ppo.policy.action_space.n)
    print('Observation space shape:', ppo.policy.observation_space.shape)
"

# Test MILP solver
python3 -c "
from optimization.milp_solver import TierMILP
from reu_decision_core import build_task

task = build_task(data_mb=1.0, task_flops=1.2e9, deadline_ms=1000.0)
state = {
    'local': {'utilization': 0.1, 'queue': 0.1, 'compute_capacity': 5.0, 'bandwidth_mbps': 20.0, 'rtt_ms': 1.0},
    'edge': [],
    'cloud': [{'availability': True, 'utilization': 0.1, 'bandwidth_mbps': 100.0, 'rtt_ms': 5.0}],
}
result = TierMILP(task, state).solve()
print('MILP tier decision:', result['tier_decision'])
print('MILP y variables:', result['y'])
print('MILP solver:', result['solver'])
print('MILP feasible:', result['feasible'])
"

# Test Safety layer
python3 -c "
from scheduling.safety import SafetyLayer

safety = SafetyLayer()
node = {'id': 'test', 'availability': True, 'utilization': 0.5, 'queue': 0.1, 'bandwidth_mbps': 10.0, 'capacity': 1.0}
accepted, reason = safety.check(node, deadline_s=1.0, estimated_latency_s=0.5)
print('Safety check:', accepted, reason)

# Test rejection
accepted, reason = safety.check(node, deadline_s=0.1, estimated_latency_s=0.5)
print('Safety rejection:', accepted, reason)
"

# Run all unit tests
python3 -m unittest discover -s tests -v
```

Expected: All models load and infer correctly, MILP selects exactly one tier, Safety layer accepts/rejects appropriately, all 22 unit tests pass.

---

## Phase 5: Communication Testing

Test Local, Edge, Cloud, and Storage communication paths.

```bash
cd /home/coreedge/Desktop/REU_Project
source /home/coreedge/Desktop/venv/bin/activate

# Test Local classifier
python3 -c "
from execution.executors import get_local_classifier
clf = get_local_classifier()
print('Local classifier status:', clf.status)
with open('test.jpg', 'rb') as f:
    result = clf.classify(f.read())
print('Local classification:', result)
"

# Test Edge classifier (all 10 nodes)
for p in 30081 30082 30083 30085 30086 30087 30088 30089 30090 30091; do
  echo -n "Edge port $p predict: "
  curl -s -o /dev/null -w "%{http_code}" -m 10 -X POST \
    -F "file=@test.jpg;type=image/jpeg" \
    http://172.16.23.129:$p/predict
  echo ""
done

# Test Cloud5 classifier
echo -n "Cloud5 predict: "
curl -s -o /dev/null -w "%{http_code}" -m 10 -X POST \
  -F "file=@test.jpg;type=image/jpeg" \
  http://172.16.23.142:8000/predict
echo ""

# Test Cloud5 storage
echo -n "Cloud5 storage: "
curl -s -o /dev/null -w "%{http_code}" -m 10 -X POST \
  -F "file=@test.jpg;type=image/jpeg" \
  http://172.16.23.142:8080/data
echo ""

# Run connectivity probe
python -m evaluation.connectivity_probe
cat evaluation/connectivity_latest.json | python3 -m json.tool
```

Expected: Local classifier returns valid result, all 10 Edge /predict endpoints return HTTP 200, Cloud5 /predict and /data return HTTP 200, connectivity probe shows all services reachable.

---

## Phase 6: Image Offloading API

Submit an image through the REU scheduler API and inspect the full decision.

```bash
cd /home/coreedge/Desktop/REU_Project
source /home/coreedge/Desktop/venv/bin/activate

# Submit image via curl to scheduler NodePort 30084
curl -s -X POST -F "file=@test.jpg;type=image/jpeg" \
  http://172.16.23.129:30084/predict | python3 -m json.tool

# Or submit via Python
python3 -c "
import requests
with open('test.jpg', 'rb') as f:
    r = requests.post('http://172.16.23.129:30084/predict', files={'file': ('test.jpg', f, 'image/jpeg')}, timeout=60)
    print(f'Status: {r.status_code}')
    data = r.json()
    print(f'Task ID: {data.get(\"task_id\")}')
    print(f'Final Tier: {data.get(\"final_tier\")}')
    print(f'Final Edge Node: {data.get(\"final_edge_node\")}')
    print(f'Classification: {data.get(\"classification\")}')
    print(f'Latency ms: {data.get(\"latency_ms\")}')
    print(f'Storage Status: {data.get(\"storage_status\")}')
    print(f'Storage ID: {data.get(\"storage_id\")}')
    print(f'Decision Overhead ms: {data.get(\"decision_overhead_ms\")}')
"

# Check last decision
curl -s -m 5 http://172.16.23.129:30084/decision | python3 -m json.tool | head -30
```

**Expected response fields:**
| Field | Description |
|-------|-------------|
| task_id | Unique task identifier |
| final_tier | Selected execution tier (local/edge/cloud) |
| final_edge_node | Selected Edge node (if tier=edge) |
| classification | {class, confidence, inference_ms} |
| latency_ms | Execution latency in milliseconds |
| storage_status | success/failed/skipped |
| storage_id | Cloud5 storage identifier |
| storage_upload_latency_ms | Storage upload time |
| decision_overhead_ms | Total scheduling overhead |
| decision | Full decision record with all stages |

**Expected curl example:**
```bash
curl -X POST http://172.16.23.129:30084/predict \
  -F "file=@test_image.jpg"
```

Response:
```json
{
  "scheduler": "REU",
  "task_id": "task-1793347131...",
  "final_tier": "local",
  "final_edge_node": null,
  "classification": {"class": "dog", "confidence": 0.956, "inference_ms": 28.9, "model": "local_cnn", "feasible": true},
  "latency_ms": 41.3,
  "storage_status": "failed",
  "storage_id": null,
  "storage_upload_latency_ms": 10.5,
  "decision_overhead_ms": 8259.9,
  "decision": { ... full decision record ... }
}
```

Note: `storage_status` will be "failed" if Cloud5 VM is not reachable on port 8080. This is expected until Cloud5 services are started.

---

## Phase 7: UE Testing

Test through the actual 5G UE data path.

### Prerequisites
- Host machine srsRAN + USRP B210 running
- Open5GS core network running on CoreEdge
- UE (5G phone or srsUE) configured with PLMN MCC=999, MNC=70

### Steps

```bash
# Phase 7a: Verify 5G RAN on host
# On host machine:
ps aux | grep gnb
# Should show gnb process running

# Phase 7b: Check Open5GS for UE registrations
# On CoreEdge VM:
curl -s -m 5 http://172.16.23.129:9090/metrics | grep -E 'ran_ue|gnb|amf_session'
# ran_ue should be >= 1 when UE is connected

# Phase 7c: Connect UE to 5G network
# On the UE device:
# 1. Configure APN with PLMN 99970
# 2. Enable mobile data
# 3. Wait for 5G registration

# Phase 7d: Get UE IP address
# On UE: check IP address (typically in 10.45.0.0/16 subnet from UPF)

# Phase 7e: Verify UE can reach CoreEdge API
# From UE browser or curl:
curl -s -m 10 http://172.16.23.129:30084/health

# Phase 7f: Upload image from UE
# From UE:
curl -X POST http://172.16.23.129:30084/predict \
  -F "file=@photo.jpg;type=image/jpeg"
```

### Expected UE Workflow
1. UE connects to 5G via srsRAN/USRP B210
2. UE gets IP from Open5GS UPF (10.45.0.0/16 subnet)
3. UE reaches CoreEdge API at 172.16.23.129:30084
4. CoreEdge processes image through REU pipeline
5. Selected tier (Local/Edge/Cloud) performs classification
6. Original image stored in Cloud5 (port 8080)
7. Result returned to UE

---

## Phase 8: Hotspot Fallback

If direct 5G UE connectivity is not available, test via mobile hotspot.

### ⚠️ Important: VMware Private IP Not Reachable from Hotspot

The CoreEdge VM's IP `172.16.23.129` is a **VMware vmnet8 private IP**. It is NOT routable from your Windows laptop on the mobile hotspot network. You will get 100% packet loss when pinging `172.16.23.129` from the laptop.

### Solution: Use Host Machine's Physical IP + Port Forwarding

You must use the **host machine's physical IP** and configure port forwarding on the host from its physical interface to the CoreEdge VM.

### Step-by-Step Fix

#### On the HOST Machine (Ubuntu where VMware runs):

```bash
# Step 1: Find host's physical IP address
ip addr show | grep -E 'inet ' | grep -v '127.0.0.1'
# Example output:
#   enp1s0: 192.168.61.6/24
#   wlp2s0: 10.1.12.33/24

# Step 2: Enable IP forwarding on the host
sudo sysctl -w net.ipv4.ip_forward=1

# Step 3: Add iptables NAT rules to forward traffic from host to CoreEdge VM
# Replace <HOST_IP> with your host's physical IP (e.g., 192.168.61.6)
# Replace <VM_IP> with CoreEdge VM IP (172.16.23.129)

# Forward port 30084 (scheduler NodePort)
sudo iptables -t nat -A PREROUTING -p tcp --dport 30084 -j DNAT --to-destination 172.16.23.129:30084
sudo iptables -t nat -A POSTROUTING -p tcp -d 172.16.23.129 --dport 30084 -j MASQUERADE
sudo iptables -A FORWARD -p tcp -d 172.16.23.129 --dport 30084 -j ACCEPT

# Forward port 5001 (local scheduler, if running)
sudo iptables -t nat -A PREROUTING -p tcp --dport 5001 -j DNAT --to-destination 172.16.23.129:5001
sudo iptables -t nat -A POSTROUTING -p tcp -d 172.16.23.129 --dport 5001 -j MASQUERADE
sudo iptables -A FORWARD -p tcp -d 172.16.23.129 --dport 5001 -j ACCEPT

# Forward Edge ports 30081-30091 (if needed for direct Edge testing)
for p in 30081 30082 30083 30085 30086 30087 30088 30089 30090 30091; do
  sudo iptables -t nat -A PREROUTING -p tcp --dport $p -j DNAT --to-destination 172.16.23.129:$p
  sudo iptables -t nat -A POSTROUTING -p tcp -d 172.16.23.129 --dport $p -j MASQUERADE
  sudo iptables -A FORWARD -p tcp -d 172.16.23.129 --dport $p -j ACCEPT
done

# Step 4: Save iptables rules (optional, for persistence)
sudo apt-get install -y iptables-persistent
sudo netfilter-persistent save
```

#### On the WINDOWS LAPTOP (connected to UE phone's hotspot):

```bash
# Step 1: Connect laptop to mobile phone's hotspot
# Step 2: Verify laptop got an IP on the hotspot subnet
ipconfig

# Step 3: Test reachability to host machine's physical IP
ping -n 3 <HOST_IP>
# Example: ping -n 3 192.168.61.6
# Expected: Reply from 192.168.61.6 (not 100% loss)

# Step 4: Test scheduler health via host IP
curl -s -m 10 http://<HOST_IP>:30084/health
# Example: curl -s -m 10 http://192.168.61.6:30084/health
# Expected: {"status":"REU scheduler running","backend_count":10,"edge_available":10,...}

# Step 5: Upload image via laptop through host IP
curl -X POST http://<HOST_IP>:30084/predict \
  -F "file=@test.jpg;type=image/jpeg"

# Or use port 5001 (local scheduler):
curl -X POST http://<HOST_IP>:5001/predict \
  -F "file=@test.jpg;type=image/jpeg"
```

### Alternative: Local Scheduler on Port 5001

If the K8s scheduler (port 30084) is not forwarding correctly, use the local scheduler running on port 5001 inside CoreEdge VM:

```bash
# On CoreEdge VM (if not already running):
cd /home/coreedge/Desktop/REU_Project/REU_PPO
source /home/coreedge/Desktop/venv/bin/activate
nohup python reu_scheduler.py > /tmp/reu_scheduler.log 2>&1 &

# Then on Windows laptop, use port 5001:
curl -s -m 10 http://<HOST_IP>:5001/health
curl -X POST http://<HOST_IP>:5001/predict -F "file=@test.jpg;type=image/jpeg"
```

### Hotspot vs 5G Distinction

- **5G UE path**: UE → srsRAN/USRP → Open5GS → CoreEdge VM (validates 5G radio path)
- **Hotspot path**: Laptop → WiFi → Router → Host → CoreEdge VM (application-level only, not 5G validation)

### Troubleshooting

| Issue | Diagnosis | Fix |
|-------|-----------|-----|
| 100% packet loss to 172.16.23.129 | VMware private IP not routable from hotspot | Use host's physical IP instead |
| Connection timeout to host IP:port | Port forwarding not configured on host | Add iptables DNAT rules on host |
| Connection refused to host IP:port | Scheduler not running on CoreEdge VM | Start scheduler: `python reu_scheduler.py` |
| Host IP not reachable | Host firewall blocking | Check host firewall: `sudo ufw status` or disable temporarily |


---

## Phase 9: Results Collection

Collect logs, CSV results, and metrics after testing.

```bash
cd /home/coreedge/Desktop/REU_Project
source /home/coreedge/Desktop/venv/bin/activate

# Collect scheduler logs (if running in K8s)
microk8s kubectl logs -l app=scheduler --tail=100 > logs/scheduler_$(date +%s).log 2>&1

# Collect Edge pod logs
microk8s kubectl logs -l 'app in (edge-node1,edge-node2,edge-node3,edge-node4,edge-node5,edge-node6,edge-node7,edge-node8,edge-node9,edge-node10)' --tail=50 > logs/edge_$(date +%s).log 2>&1

# Collect Open5GS logs
journalctl -u open5gs-amfd --since "1 hour ago" > logs/open5gs_amf_$(date +%s).log 2>&1
journalctl -u open5gs-upfd --since "1 hour ago" > logs/open5gs_upf_$(date +%s).log 2>&1

# Run connectivity probe and save
python -m evaluation.connectivity_probe

# Run benchmark tests
python3 -c "
from evaluation.benchmarks import compare_edge_baselines, workload_levels
print('Workload levels:', workload_levels())
"

# Collect model metrics
cat models/training_report.json | python3 -m json.tool
cat models/gru/gru_checkpoint.metrics.json | python3 -m json.tool
cat models/gat/gat_checkpoint.metrics.json | python3 -m json.tool
cat models/ppo/ppo_policy.metrics.json | python3 -m json.tool

# Verify Cloud5 storage (if reachable)
curl -s -m 10 http://172.16.23.142:8080/ | python3 -m json.tool
```

**Log locations:**
- Scheduler: `microk8s kubectl logs -l app=scheduler`
- Edge pods: `microk8s kubectl logs -l app=edge-node*`
- Open5GS AMF: `journalctl -u open5gs-amfd`
- Open5GS UPF: `journalctl -u open5gs-upfd`
- CoreEdge system: `/var/log/syslog` or `journalctl`

**Expected test artifacts:**
- `tests/` - Unit test results
- `evaluation/connectivity_latest.json` - Connectivity probe results
- `models/training_report.json` - Model training metrics
- `models/*/checkpoint.metrics.json` - Individual model metrics
- `logs/` - Service logs (create as needed)

---

## Troubleshooting

| Issue | Diagnosis | Fix |
|-------|-----------|-----|
| Edge /health returns 404 | Wrong endpoint or pod not ready | Use /health on port 30081-30091, check `microk8s kubectl get pods` |
| Cloud5 ports 8000/8080 unreachable | Docker containers not running on Cloud5 | SSH to Cloud5, `docker start cloud-node cloud-storage` |
| Scheduler not responding | Scheduler pod not running | `microk8s kubectl get deployment scheduler`, check pod logs |
| PPO action space mismatch | Testing with fewer than 10 Edge nodes | Use all 10 Edge nodes or expect Safety fallback |
| Storage status "failed" | Cloud5 unreachable | Start Cloud5 Docker containers, verify port 8080 |
| Local classifier fails | Checkpoint missing or corrupted | Retrain: `python -m execution.train_local_classifier` |
| No UE registration | srsRAN not running or UE misconfigured | Check `ps aux \| grep gnb`, verify UE APN/PLMN settings |
