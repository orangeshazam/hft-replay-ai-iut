"""Shared saved-model inference helpers for the interactive replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .features import FeatureRow
from .models import load_checkpoint, load_cnn_checkpoint, predict_proba, standardize


def predict_walk_forward(market_features, index: int, checkpoint_base: Path, metadata) -> list[float]:
    import xgboost as xgb

    if tuple(metadata["feature_names"]) != market_features.names:
        raise ValueError("Replay features do not match the trained model")
    now = int(market_features.time_ns[index])
    block = next((i for i, bounds in enumerate(metadata["walk_forward_blocks"])
                  if bounds["start_ns"] <= now < bounds["end_ns"]), None)
    if block is None:
        raise ValueError("No saved model for this forecast time")
    row = market_features.values[index:index + 1]

    def predict(label):
        model = xgb.Booster(params={"nthread": 1})
        model.load_model(checkpoint_base.parent / "blocks" / f"{block}-{label}.ubj")
        return model.inplace_predict(row)[0]

    if metadata["selected_variant"] == "multiclass":
        probabilities = predict("multiclass")
    else:
        move, up = predict("move"), predict("sign")
        probabilities = np.asarray([move * (1 - up), 1 - move, move * up])
    probabilities[1] *= metadata["flat_multiplier"]
    return (probabilities / probabilities.sum()).tolist()


def predict_microstructure(market_features, index: int, checkpoint_base: Path, metadata) -> list[float]:
    """Run the saved fixed XGBoost model on causal microstructure features."""
    if metadata.get("model") == "xgboost_walk_forward":
        return predict_walk_forward(market_features, index, checkpoint_base, metadata)
    if metadata.get("model") != "xgboost":
        raise ValueError(f"Unsupported microstructure checkpoint: {metadata.get('model')}")
    import xgboost as xgb

    if tuple(metadata["feature_names"]) != market_features.names:
        raise ValueError("Replay features do not match the trained model")
    model = xgb.Booster(params={"nthread": 1})
    model.load_model(checkpoint_base.with_suffix(".ubj"))
    probabilities = np.asarray(
        model.inplace_predict(market_features.values[index:index + 1])[0], dtype=np.float64,
    )
    probabilities[1] *= metadata.get("flat_multiplier", 1.0)
    probabilities /= probabilities.sum()
    return probabilities.tolist()


def predict_window(
    rows: list[FeatureRow],
    index: int,
    checkpoint_base: Path,
) -> tuple[list[float], dict[str, Any]]:
    model_metadata_path = checkpoint_base.with_suffix(".json")
    import json

    with model_metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    lookback_rows = int(metadata["sequence_steps"])
    start = index - lookback_rows + 1
    if start < 0:
        raise ValueError("not enough recorded history to create the model input")
    window = rows[start:index + 1]
    if len(window) != lookback_rows or any(row.segment_id != rows[index].segment_id for row in window):
        raise ValueError("selected model window crosses a recording gap")
    values = np.asarray([[row.values for row in window]], dtype=np.float32)
    mean = np.asarray(metadata["mean"], dtype=np.float32)
    scale = np.asarray(metadata["scale"], dtype=np.float32)
    values = standardize(values, mean, scale)
    if metadata["model"] == "cnn":
        import torch

        model, _ = load_cnn_checkpoint(checkpoint_base)
        with torch.no_grad():
            probabilities = torch.softmax(model(torch.as_tensor(values)), dim=1).numpy()[0]
    else:
        model, _ = load_checkpoint(checkpoint_base)
        probabilities = predict_proba(model, values)[0]
    return probabilities.tolist(), metadata
