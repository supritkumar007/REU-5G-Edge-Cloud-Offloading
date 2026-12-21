from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from monitoring.monitor import load_testbed_config
from prediction.gru_training import train_gru_from_corpus
from scheduling.ppo_training import build_ppo_examples, train_ppo
from topology.gat_training import build_gat_dataset, train_gat

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def train_all(corpus_path: Path, ppo_timesteps: int = 5000) -> Dict[str, Any]:
    config = load_testbed_config()
    gru_checkpoint = PROJECT_ROOT / config["model_paths"]["gru"]
    gat_checkpoint = PROJECT_ROOT / config["model_paths"]["gat"]
    ppo_checkpoint = PROJECT_ROOT / config["model_paths"]["ppo"]

    gru_metrics = train_gru_from_corpus(corpus_path, gru_checkpoint, window=10)
    features, adjacency, targets, timestamps = build_gat_dataset(corpus_path, gru_checkpoint)
    gat_metrics = train_gat(
        features,
        adjacency,
        targets,
        np.asarray(timestamps, dtype=np.float64),
        gat_checkpoint,
    )
    task = {
        "data_mb": float(config["cloud"].get("calibration_payload_mb", 0.036710739)),
        "task_flops": 120_000_000.0,
        "deadline_ms": 1000.0,
    }
    ppo_examples, ppo_timestamps = build_ppo_examples(
        corpus_path,
        PROJECT_ROOT / "config" / "testbed.yaml",
        gru_checkpoint,
        gat_checkpoint,
        task,
    )
    ppo_metrics = train_ppo(ppo_examples, ppo_timestamps, ppo_checkpoint, timesteps=ppo_timesteps)
    result = {
        "data_source": "live_edge_metrics_endpoints",
        "corpus": str(corpus_path),
        "task_profile": task,
        "gru": gru_metrics,
        "gat": gat_metrics,
        "ppo": ppo_metrics,
        "caveat": "Metrics are preliminary, workload-specific, and based on the collected passive window. Collect longer varied-load telemetry and repeat held-out evaluations before claiming system improvements.",
    }
    report_path = PROJECT_ROOT / "models" / "training_report.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate REU GRU, GAT and masked PPO from measured telemetry.")
    parser.add_argument("--corpus", type=Path, default=PROJECT_ROOT / "data" / "telemetry" / "edge_history.json")
    parser.add_argument("--ppo-timesteps", type=int, default=5000)
    parser.add_argument("--collect", action="store_true", help="Capture a fresh retained telemetry window before training")
    args = parser.parse_args()
    if args.collect:
        from prediction.telemetry_data import collect_training_corpus, save_corpus
        save_corpus(collect_training_corpus(load_testbed_config()), args.corpus)
    print(json.dumps(train_all(args.corpus, args.ppo_timesteps), indent=2))


if __name__ == "__main__":
    main()
