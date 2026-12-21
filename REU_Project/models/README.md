# REU model checkpoints

The current checkpoint files were trained in CoreEdge from `data/telemetry/edge_history.json`, exported from the live Edge `/metrics` endpoints.

- `gru/gru_checkpoint.pt`: GRU predicting the six-feature next Edge state with train-only normalization and validation-fitted residual blends. Latest held-out RMSE is `0.0805` versus persistence RMSE `0.0691`; it still does not beat persistence on test. Queue and workload were constant.
- `gat/gat_checkpoint.pt`: GAT using measured-RTT two-nearest-neighbor topology with self-loops. Its target is a documented current-resource suitability proxy. Latest held-out top-1 agreement is `0.44` on nine snapshots, mean proxy regret `0.0058`, and rank-correlation proxy `0.40`; this is small-sample ranking validation, not measured latency gain.
- `ppo/ppo_policy.zip`: Stable-Baselines3 Contrib `MaskablePPO` choosing among Edge nodes only. Latest 15-snapshot chronological test mean proxy cost is `0.2337`, equal to oracle, compared with min-queue `0.2569` and random `0.2802`; deadline miss was zero on these samples. PPO selected Edge9 in every test sample, matching oracle throughout, so this is not evidence of robust generalization. Maximum-capacity is unavailable because compute capacity is not exposed. Queue is constant, making min-queue nondiscriminating. The energy term is a CPU/memory proxy; no power meter is exposed.

All three checkpoints load in CoreEdge inference. Results remain preliminary: telemetry covers about one minute, queue/workload were constant at zero, compute capacity is not exposed, and the GRU did not beat persistence on held-out test data. GAT/PPO optimize a measured-resource suitability proxy, not a directly labeled task-latency/energy objective. Do not claim system-level latency, energy, or deadline improvements until longer varied-load data, repeated seeds, direct power measurements, and ablations are collected.

Reproduce the models after collecting a fresh telemetry snapshot:

```bash
python -m evaluation.train_reu_models --collect --ppo-timesteps 5000
```

Training and inference run in CoreEdge. Cloud5 receives task payloads only. The existing virtualenv is `/home/coreedge/Desktop/venv` (next to `REU_Project`, not inside it), and it already has CPU Torch 2.9.1 plus the PPO dependencies. From the project directory, activate and run:

```bash
source ../venv/bin/activate
python -m evaluation.train_reu_models --collect --ppo-timesteps 5000
```

Only install CPU Torch if `python -c 'import torch; print(torch.__version__)'` fails in that activated environment.
