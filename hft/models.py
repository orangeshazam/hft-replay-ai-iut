"""Team-implemented NumPy classifiers and metrics for direction prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

CLASS_NAMES = ("down", "flat", "up")


def fit_standardizer(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=tuple(range(values.ndim - 1)))
    scale = values.std(axis=tuple(range(values.ndim - 1)))
    scale[scale < 1e-8] = 1.0
    return mean, scale


def standardize(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (values - mean) / scale


def _one_hot(labels: np.ndarray) -> np.ndarray:
    return np.eye(3, dtype=np.float64)[labels]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def train_softmax(
    values: np.ndarray,
    labels: np.ndarray,
    epochs: int = 40,
    learning_rate: float = 0.05,
    l2: float = 1e-4,
    seed: int = 7,
    batch_size: int = 512,
    class_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Multiclass logistic regression with explicit cross-entropy gradients."""
    values = values.reshape(len(values), -1).astype(np.float64)
    labels = labels.astype(np.int64)
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 0.01, (values.shape[1], 3))
    bias = np.zeros(3)
    targets = _one_hot(labels)
    for _ in range(epochs):
        order = rng.permutation(len(values))
        for start in range(0, len(values), batch_size):
            batch = order[start:start + batch_size]
            probabilities = _softmax(values[batch] @ weights + bias)
            if class_weights is None:
                error = (probabilities - targets[batch]) / len(batch)
            else:
                example_weights = class_weights[labels[batch]]
                error = (
                    (probabilities - targets[batch]) * example_weights[:, None]
                    / example_weights.sum()
                )
            weights -= learning_rate * (values[batch].T @ error + l2 * weights)
            bias -= learning_rate * error.sum(axis=0)
    return {"weights": weights, "bias": bias}


def train_mlp(
    values: np.ndarray,
    labels: np.ndarray,
    hidden_units: int = 32,
    epochs: int = 40,
    learning_rate: float = 0.02,
    l2: float = 1e-4,
    seed: int = 7,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Two-layer ReLU classifier with manual backpropagation."""
    values = values.reshape(len(values), -1).astype(np.float64)
    labels = labels.astype(np.int64)
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, np.sqrt(2 / values.shape[1]), (values.shape[1], hidden_units))
    b1 = np.zeros(hidden_units)
    w2 = rng.normal(0, np.sqrt(2 / hidden_units), (hidden_units, 3))
    b2 = np.zeros(3)
    targets = _one_hot(labels)
    for _ in range(epochs):
        order = rng.permutation(len(values))
        for start in range(0, len(values), batch_size):
            batch = order[start:start + batch_size]
            batch_values = values[batch]
            hidden_pre = batch_values @ w1 + b1
            hidden = np.maximum(hidden_pre, 0)
            probabilities = _softmax(hidden @ w2 + b2)
            output_gradient = (probabilities - targets[batch]) / len(batch)
            hidden_gradient = (output_gradient @ w2.T) * (hidden_pre > 0)
            w2 -= learning_rate * (hidden.T @ output_gradient + l2 * w2)
            b2 -= learning_rate * output_gradient.sum(axis=0)
            w1 -= learning_rate * (batch_values.T @ hidden_gradient + l2 * w1)
            b1 -= learning_rate * hidden_gradient.sum(axis=0)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def predict_proba(model: dict[str, np.ndarray], values: np.ndarray) -> np.ndarray:
    values = values.reshape(len(values), -1).astype(np.float64)
    if "weights" in model:
        return _softmax(values @ model["weights"] + model["bias"])
    hidden = np.maximum(values @ model["w1"] + model["b1"], 0)
    return _softmax(hidden @ model["w2"] + model["b2"])


def persistence_predictions(
    values: np.ndarray,
    horizon_seconds: int = 3,
    threshold_bps: float = 0.1,
) -> np.ndarray:
    """Repeat the trailing return sign for the selected forecast horizon."""
    return_index = {1: 0, 3: 1, 5: 2}[horizon_seconds]
    last_return = values[:, -1, return_index]
    return np.where(last_return > threshold_bps, 2, np.where(last_return < -threshold_bps, 0, 1))


def majority_predictions(labels: np.ndarray) -> np.ndarray:
    majority = int(np.bincount(labels.astype(np.int64), minlength=3).argmax())
    return np.full(len(labels), majority, dtype=np.int64)


def train_cnn(
    values: np.ndarray,
    labels: np.ndarray,
    epochs: int = 30,
    learning_rate: float = 0.001,
    seed: int = 7,
) -> tuple[Any, Any]:
    """Train a small temporal 1D CNN from random initialization."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)

    x = torch.as_tensor(values, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    model = create_temporal_cnn(x.shape[-1], nn)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    return model, torch


def create_temporal_cnn(features: int, nn: Any | None = None) -> Any:
    if nn is None:
        from torch import nn

    class TemporalCNN(nn.Module):
        def __init__(self, feature_count: int) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv1d(feature_count, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(16, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(16, 3),
            )

        def forward(self, batch: Any) -> Any:
            return self.layers(batch.transpose(1, 2))

    return TemporalCNN(features)


def save_cnn_checkpoint(path: Path, model: Any, metadata: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path.with_suffix(".pt"))
    with path.with_suffix(".json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)


def load_cnn_checkpoint(path: Path) -> tuple[Any, dict[str, Any]]:
    import torch

    with path.with_suffix(".json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    model = create_temporal_cnn(int(metadata["feature_count"]))
    state_dict = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def verify_softmax_gradient(values: np.ndarray, labels: np.ndarray, epsilon: float = 1e-5) -> float:
    """Return maximum finite-difference error for the implemented softmax gradient."""
    values = values.astype(np.float64)
    targets = _one_hot(labels.astype(np.int64))
    weights = np.arange(values.shape[1] * 3, dtype=np.float64).reshape(values.shape[1], 3) / 17
    logits = values @ weights
    probabilities = _softmax(logits)
    analytical = values.T @ (probabilities - targets) / len(values)

    def loss(candidate: np.ndarray) -> float:
        probabilities = _softmax(values @ candidate)
        return float(-np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-15)).mean())

    numerical = np.zeros_like(weights)
    for index in np.ndindex(weights.shape):
        plus, minus = weights.copy(), weights.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical[index] = (loss(plus) - loss(minus)) / (2 * epsilon)
    return float(np.max(np.abs(analytical - numerical)))


def classification_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    confusion = np.zeros((3, 3), dtype=np.int64)
    for truth, guess in zip(actual, predicted):
        confusion[int(truth), int(guess)] += 1
    precision: list[float] = []
    recall: list[float] = []
    f1: list[float] = []
    support: list[int] = []
    for class_id in range(3):
        tp = int(confusion[class_id, class_id])
        predicted_count = int(confusion[:, class_id].sum())
        actual_count = int(confusion[class_id, :].sum())
        p = tp / predicted_count if predicted_count else 0.0
        r = tp / actual_count if actual_count else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
        support.append(actual_count)
    return {
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": float(np.mean(f1)),
        "classes": {
            name: {"precision": precision[i], "recall": recall[i], "f1": f1[i], "support": support[i]}
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": confusion.tolist(),
    }


def save_checkpoint(path: Path, model: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **model)
    with path.with_suffix(".json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)


def load_checkpoint(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        model = {key: archive[key] for key in archive.files}
    with path.with_suffix(".json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    return model, metadata
