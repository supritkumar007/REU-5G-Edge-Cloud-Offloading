from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch
import torch.nn as nn

from prediction.gru_model import FEATURE_NAMES, GRUNetwork, regression_metrics
from prediction.telemetry_data import chronological_masks, load_gru_windows


def train_gru(
    sequences: np.ndarray,
    targets: np.ndarray,
    timestamps: Sequence[float],
    checkpoint: Path | str,
    *,
    epochs: int = 250,
    patience: int = 25,
    learning_rate: float = 1e-3,
    seed: int = 17,
    data_source: str = "measured_telemetry",
) -> Dict[str, Any]:
    """Fit with chronological holdout and persist scaler, split, and test metrics."""
    sequences = np.asarray(sequences, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if sequences.ndim != 3 or sequences.shape[2] != len(FEATURE_NAMES):
        raise ValueError(f"sequences must have shape [samples, window, {len(FEATURE_NAMES)}]")
    if len(sequences) != len(targets) or len(sequences) != len(timestamps):
        raise ValueError("sequence, target, and timestamp sample counts must agree")
    train_mask, validation_mask, test_mask = chronological_masks(timestamps)
    if min(int(train_mask.sum()), int(validation_mask.sum()), int(test_mask.sum())) < 10:
        raise ValueError("Each chronological GRU partition must contain at least 10 samples")

    torch.manual_seed(seed)
    np.random.seed(seed)
    train_values = np.concatenate([sequences[train_mask].reshape(-1, len(FEATURE_NAMES)), targets[train_mask]], axis=0)
    mean = train_values.mean(axis=0).astype(np.float32)
    std = np.maximum(train_values.std(axis=0), 1e-5).astype(np.float32)

    normalized_sequences = (sequences - mean) / std
    normalized_targets = (targets - mean) / std
    x = torch.tensor(normalized_sequences, dtype=torch.float32)
    y = torch.tensor(normalized_targets, dtype=torch.float32)
    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    test_indices = np.flatnonzero(test_mask)

    model = GRUNetwork()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_state = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    completed_epochs = 0

    for epoch in range(epochs):
        model.train()
        permutation = np.random.permutation(train_indices)
        for batch_start in range(0, len(permutation), 64):
            batch = permutation[batch_start:batch_start + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(x[batch]), y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(model(x[validation_indices]), y[validation_indices]).item())
        completed_epochs = epoch + 1
        if validation_loss < best_val_loss - 1e-6:
            best_val_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("GRU training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        normalized_validation_predictions = model(x[validation_indices]).numpy()
        normalized_predictions = model(x[test_indices]).numpy()
    validation_predictions = normalized_validation_predictions * std + mean
    validation_truth = targets[validation_indices]
    validation_persistence = sequences[validation_indices, -1, :]
    predictions = normalized_predictions * std + mean
    truth = targets[test_indices]
    persistence_predictions = sequences[test_indices, -1, :]
    validation_delta = validation_predictions - validation_persistence
    validation_residual = validation_truth - validation_persistence
    blend_weights = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    for feature_index in range(len(FEATURE_NAMES)):
        numerator = float(np.dot(validation_delta[:, feature_index], validation_residual[:, feature_index]))
        denominator = float(np.dot(validation_delta[:, feature_index], validation_delta[:, feature_index]))
        if denominator > 1e-10:
            blend_weights[feature_index] = np.clip(numerator / denominator, 0.0, 1.0)
    validation_blended = validation_persistence + blend_weights * validation_delta
    test_blended = persistence_predictions + blend_weights * (predictions - persistence_predictions)
    metrics = {
        "validation_raw_gru": regression_metrics(validation_predictions, validation_truth),
        "validation_blended": regression_metrics(validation_blended, validation_truth),
        "persistence_baseline_validation": regression_metrics(validation_persistence, validation_truth),
        "test_raw_gru": regression_metrics(predictions, truth),
        "test_blended": regression_metrics(test_blended, truth),
        "persistence_baseline_test": regression_metrics(persistence_predictions, truth),
        "blend_weights_by_feature": {name: float(blend_weights[index]) for index, name in enumerate(FEATURE_NAMES)},
        "validation_normalized_mse": best_val_loss,
        "samples": {
            "total": int(len(sequences)),
            "train": int(train_mask.sum()),
            "validation": int(validation_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "epochs_completed": completed_epochs,
        "data_source": data_source,
        "feature_names": list(FEATURE_NAMES),
        "trained_at_unix": time.time(),
    }
    checkpoint_path = Path(checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "normalizer_mean": mean.tolist(),
        "normalizer_std": std.tolist(),
        "blend_weights": blend_weights.tolist(),
        "feature_names": list(FEATURE_NAMES),
        "window_size": int(sequences.shape[1]),
        "metrics": metrics,
    }, checkpoint_path)
    metrics_path = checkpoint_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def train_gru_from_corpus(corpus_path: Path | str, checkpoint: Path | str, **kwargs: Any) -> Dict[str, Any]:
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    sequences, targets, timestamps, _ = load_gru_windows(corpus, window=int(kwargs.pop("window", 10)))
    return train_gru(
        sequences,
        targets,
        timestamps,
        checkpoint,
        data_source=str(corpus.get("data_source", "unknown")),
        **kwargs,
    )
