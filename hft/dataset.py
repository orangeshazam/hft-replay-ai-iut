"""Chronological splits and fixed-length, gap-safe model sequences."""

from __future__ import annotations

from dataclasses import dataclass

from .features import FeatureRow


@dataclass(frozen=True, slots=True)
class SplitBounds:
    train_start_ns: int
    train_end_ns: int
    validation_start_ns: int
    validation_end_ns: int
    test_start_ns: int
    test_end_ns: int


@dataclass(frozen=True, slots=True)
class Sample:
    time_ns: int
    values: tuple[tuple[float, ...], ...]
    label: int


def chronological_bounds(
    rows: list[FeatureRow],
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> SplitBounds:
    if not rows:
        raise ValueError("cannot split an empty dataset")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must be positive and sum to less than one")
    rows = sorted(rows, key=lambda row: row.time_ns)
    train_cut = max(1, int(len(rows) * train_fraction))
    validation_cut = max(train_cut + 1, int(len(rows) * (train_fraction + validation_fraction)))
    if validation_cut >= len(rows):
        raise ValueError("dataset is too short for the requested splits")
    return SplitBounds(
        train_start_ns=rows[0].time_ns,
        train_end_ns=rows[train_cut].time_ns,
        validation_start_ns=rows[train_cut].time_ns,
        validation_end_ns=rows[validation_cut].time_ns,
        test_start_ns=rows[validation_cut].time_ns,
        test_end_ns=rows[-1].time_ns + 1,
    )


def build_sequences(
    rows: list[FeatureRow],
    labels: list[int | None],
    horizon_seconds: int,
    split: str,
    bounds: SplitBounds,
    interval_ms: int = 250,
    lookback_seconds: int = 5,
) -> list[Sample]:
    if len(rows) != len(labels):
        raise ValueError("features and labels must have matching row counts")
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unknown split: {split}")
    if horizon_seconds <= 0 or lookback_seconds <= 0:
        raise ValueError("horizon and lookback must be positive")
    lower, upper = {
        "train": (bounds.train_start_ns, bounds.train_end_ns),
        "validation": (bounds.validation_start_ns, bounds.validation_end_ns),
        "test": (bounds.test_start_ns, bounds.test_end_ns),
    }[split]
    interval_ns = interval_ms * 1_000_000
    lookback_steps = lookback_seconds * 1000 // interval_ms
    horizon_steps = horizon_seconds * 1000 // interval_ms
    feature_history_ns = lookback_seconds * 1_000_000_000
    samples: list[Sample] = []
    for index in range(lookback_steps, len(rows) - horizon_steps):
        first = rows[index - lookback_steps]
        current = rows[index]
        target = rows[index + horizon_steps]
        if current.time_ns < lower or target.time_ns >= upper or labels[index] is None:
            continue
        if current.time_ns - feature_history_ns < lower:
            continue
        window = rows[index - lookback_steps:index + 1]
        if window[0].time_ns < lower or window[0].segment_id != current.segment_id or target.segment_id != current.segment_id:
            continue
        if any(
            right.time_ns - left.time_ns != interval_ns or right.segment_id != current.segment_id
            for left, right in zip(window, window[1:])
        ):
            continue
        samples.append(Sample(current.time_ns, tuple(row.values for row in window), int(labels[index])))
    return samples
