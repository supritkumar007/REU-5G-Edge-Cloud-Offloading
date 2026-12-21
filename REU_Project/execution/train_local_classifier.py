"""Train a local image classifier (PyTorch CNN) for the Local execution tier.

Generates synthetic CIFAR-10-style training data with distinct per-class
patterns and saves a checkpoint usable by execution/executors.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from execution.executors import _LocalCNN, LOCAL_LABELS, LOCAL_MODEL_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _generate_synthetic_data(
    samples_per_class: int = 500,
    image_size: int = 32,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic image data with distinct per-class patterns."""
    rng = np.random.default_rng(seed)
    num_classes = len(LOCAL_LABELS)
    images = []
    labels = []

    base_colors = np.array([
        [0.85, 0.15, 0.15],
        [0.15, 0.85, 0.15],
        [0.15, 0.15, 0.85],
        [0.85, 0.85, 0.15],
        [0.85, 0.15, 0.85],
        [0.15, 0.85, 0.85],
        [0.50, 0.50, 0.50],
        [0.90, 0.50, 0.15],
        [0.50, 0.15, 0.90],
        [0.90, 0.90, 0.90],
    ], dtype=np.float32)

    for class_idx in range(num_classes):
        base_color = base_colors[class_idx]
        for _ in range(samples_per_class):
            img = rng.normal(0.45, 0.08, size=(image_size, image_size, 3)).astype(np.float32)
            img += base_color[None, None, :] * 0.45

            coords_y, coords_x = np.mgrid[0:image_size, 0:image_size].astype(np.float32) / image_size
            pattern_type = class_idx % 4
            freq = 1.0 + class_idx * 0.4
            if pattern_type == 0:
                img += 0.25 * np.sin(2 * np.pi * freq * coords_x)[:, :, None]
            elif pattern_type == 1:
                img += 0.25 * np.cos(2 * np.pi * freq * coords_y)[:, :, None]
            elif pattern_type == 2:
                img += 0.25 * ((coords_x * freq) % 1.0)[:, :, None]
            else:
                img += 0.25 * ((coords_y * freq) % 1.0)[:, :, None]

            img = np.clip(img, 0.0, 1.0)
            images.append(img)
            labels.append(class_idx)

    images = np.stack(images).transpose(0, 3, 1, 2)
    labels = np.asarray(labels, dtype=np.int64)
    return images, labels


def train_local_classifier(
    checkpoint: Path = LOCAL_MODEL_PATH,
    epochs: int = 40,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    seed: int = 7,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images, labels = _generate_synthetic_data()
    n = len(images)
    indices = np.random.permutation(n)
    n_train = int(0.8 * n)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    train_images = torch.tensor(images[train_idx], dtype=torch.float32)
    train_labels = torch.tensor(labels[train_idx], dtype=torch.long)
    test_images = torch.tensor(images[test_idx], dtype=torch.float32)
    test_labels = torch.tensor(labels[test_idx], dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(test_images, test_labels),
        batch_size=batch_size,
        shuffle=False,
    )

    model = _LocalCNN(num_classes=len(LOCAL_LABELS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                predicted = torch.argmax(logits, dim=1)
                total += yb.size(0)
                correct += (predicted == yb).sum().item()
        acc = correct / max(total, 1)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "classes": LOCAL_LABELS,
        "num_classes": len(LOCAL_LABELS),
        "accuracy": best_acc,
        "trained_at_unix": time.time(),
    }, checkpoint)

    return {
        "checkpoint": str(checkpoint),
        "test_accuracy": best_acc,
        "train_samples": int(n_train),
        "test_samples": int(n - n_train),
        "epochs": epochs,
        "classes": LOCAL_LABELS,
        "device": str(device),
    }


if __name__ == "__main__":
    result = train_local_classifier()
    print(json.dumps(result, indent=2))
