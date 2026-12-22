"""Honest price illustrations for the directional replay dashboard.

The classifier predicts a direction, not a dollar price. A displayed price
projection therefore uses the median move for the predicted class, measured
only on the training portion of the same recording.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

from .features import FeatureRow, direction_label


def training_class_moves(
    rows: list[FeatureRow], metadata: dict[str, Any]
) -> tuple[float, float, float]:
    """Return class median forward changes in basis points, without test leakage."""
    horizon = int(metadata["horizon_seconds"])
    steps = horizon * 1000 // int(metadata["interval_ms"])
    lower, upper = metadata["split_bounds_ns"]["train"]
    threshold = float(metadata["threshold_bps"])
    moves: list[list[float]] = [[], [], []]
    for index, row in enumerate(rows[:-steps]):
        future = rows[index + steps]
        if not (lower <= row.time_ns and future.time_ns < upper):
            continue
        if row.segment_id != future.segment_id:
            continue
        if future.time_ns - row.time_ns != horizon * 1_000_000_000:
            continue
        label = direction_label(row.mid, future.mid, threshold)
        moves[label].append(10_000 * math.log(future.mid / row.mid))
    if any(not class_moves for class_moves in moves):
        raise ValueError("Training data does not contain all three movement classes")
    return tuple(median(class_moves) for class_moves in moves)


def projected_price(current_mid: float, predicted_class: int, class_moves_bps: tuple[float, float, float]) -> float:
    """Map a direction decision to its training-only illustrative price level."""
    if predicted_class not in (0, 1, 2):
        raise ValueError("predicted_class must be down, flat, or up")
    return current_mid * math.exp(class_moves_bps[predicted_class] / 10_000)


def valid_test_observations(
    rows: list[FeatureRow], metadata: dict[str, Any], spacing_seconds: int = 15
) -> list[int]:
    """Pick evenly spaced held-out moments with complete history and outcomes."""
    horizon = int(metadata["horizon_seconds"])
    interval_ms = int(metadata["interval_ms"])
    future_steps = horizon * 1000 // interval_ms
    history_steps = max(20_000 // interval_ms, int(metadata["sequence_steps"]) - 1)
    lower, upper = metadata["split_bounds_ns"]["test"]
    chosen: list[int] = []
    # Start on a regular 15-second grid after the test split's model lookback.
    next_time = lower + max(spacing_seconds, 5) * 1_000_000_000
    for index in range(history_steps, len(rows) - future_steps):
        row = rows[index]
        if row.time_ns < next_time or not lower <= row.time_ns < upper:
            continue
        past = rows[index - history_steps]
        model_start = rows[index - int(metadata["sequence_steps"]) + 1]
        future = rows[index + future_steps]
        if model_start.time_ns < lower:
            continue
        if past.segment_id != row.segment_id or future.segment_id != row.segment_id:
            continue
        if row.time_ns - past.time_ns != history_steps * interval_ms * 1_000_000:
            continue
        if future.time_ns - row.time_ns != horizon * 1_000_000_000 or future.time_ns >= upper:
            continue
        chosen.append(index)
        next_time = row.time_ns + spacing_seconds * 1_000_000_000
    return chosen
