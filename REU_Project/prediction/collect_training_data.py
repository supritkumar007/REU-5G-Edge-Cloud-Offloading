from __future__ import annotations

import argparse
from pathlib import Path

from monitoring.monitor import load_testbed_config
from prediction.telemetry_data import collect_training_corpus, save_corpus

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export retained live Edge metrics as model training data.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "telemetry" / "edge_history.json",
    )
    args = parser.parse_args()
    corpus = collect_training_corpus(load_testbed_config())
    saved = save_corpus(corpus, args.output)
    counts = {node["id"]: len(node.get("samples", [])) for node in corpus["nodes"]}
    print(f"saved={saved}")
    print(f"samples_by_node={counts}")
    print(f"data_source={corpus['data_source']}")


if __name__ == "__main__":
    main()
