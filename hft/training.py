"""Build the experiment dataset, train baselines and models, and score a holdout."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .dataset import SplitBounds, build_sequences, chronological_bounds
from .features import FEATURE_NAMES, build_features, build_labels
from .models import (
    classification_metrics,
    fit_standardizer,
    persistence_predictions,
    predict_proba,
    save_checkpoint,
    save_cnn_checkpoint,
    train_cnn,
    train_mlp,
    train_softmax,
)
from .simulation import TradingCosts, simulate, simulate_ordered


def _read_parquet(directory: Path) -> list[dict[str, Any]]:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files found under {directory}")
    return [row for file in files for row in pq.read_table(file).to_pylist()]


def _prediction_metrics(actual: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    return classification_metrics(actual, predictions)


def _chronological_split_by_day(rows) -> tuple[SplitBounds, dict[str, list[str]]]:
    day_numbers = sorted({row.time_ns // 86_400_000_000_000 for row in rows})
    days = [
        datetime.fromtimestamp(day_number * 86_400, timezone.utc).date().isoformat()
        for day_number in day_numbers
    ]
    if len(days) < 3:
        return chronological_bounds(rows), {}
    return _split_full_days(days)


def _split_full_days(days: list[str]) -> tuple[SplitBounds, dict[str, list[str]]]:
    train_count = max(1, int(len(days) * 0.60))
    validation_count = max(1, int(len(days) * 0.20))
    if train_count + validation_count >= len(days):
        train_count, validation_count = len(days) - 2, 1
    train_days = days[:train_count]
    validation_days = days[train_count:train_count + validation_count]
    test_days = days[train_count + validation_count:]

    next_day = (datetime.fromisoformat(test_days[-1]) + timedelta(days=1)).date().isoformat()
    bounds = SplitBounds(
        train_start_ns=_day_start_ns(train_days[0]),
        train_end_ns=_day_start_ns(validation_days[0]),
        validation_start_ns=_day_start_ns(validation_days[0]),
        validation_end_ns=_day_start_ns(test_days[0]),
        test_start_ns=_day_start_ns(test_days[0]),
        test_end_ns=_day_start_ns(next_day),
    )
    return bounds, {
        "train": [train_days[0], train_days[-1]],
        "validation": [validation_days[0], validation_days[-1]],
        "test": [test_days[0], test_days[-1]],
    }


@dataclass
class TrainingArrays:
    values: np.ndarray
    labels: np.ndarray
    times: np.ndarray


def _arrays(samples) -> TrainingArrays:
    return TrainingArrays(
        np.asarray([sample.values for sample in samples], dtype=np.float32),
        np.fromiter((sample.label for sample in samples), dtype=np.int64, count=len(samples)),
        np.fromiter((sample.time_ns for sample in samples), dtype=np.int64, count=len(samples)),
    )


def _prepare_daily_partitions(data_directory, days, bounds, interval_ms, horizon, threshold, stride):
    """Build features for one UTC partition at a time and keep compact sampled arrays."""
    arrays = {name: [] for name in ("train", "validation", "test")}
    replay_files = []
    total = 0
    global_sum = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    square_sum = np.zeros_like(global_sum)
    class_moves: list[list[np.ndarray]] = [[], [], []]
    horizon_steps = horizon * 1000 // interval_ms
    for day in days:
        book = data_directory / "books" / f"{day}.parquet"
        tape = data_directory / "trades" / f"{day}.parquet"
        features = build_features(pq.read_table(book).to_pylist(), pq.read_table(tape).to_pylist(), interval_ms)
        cutoff = features[0].time_ns
        split = "train" if cutoff < bounds.train_end_ns else "validation" if cutoff < bounds.test_start_ns else "test"
        labels = build_labels(features, interval_ms, threshold)[horizon]
        samples = build_sequences(features, labels, horizon, split, bounds, interval_ms)[::stride]
        if not samples:
            raise ValueError(f"No eligible {horizon}s examples on {day}; check the imported partition")
        prepared = _arrays(samples)
        arrays[split].append(prepared)
        if split == "train":
            values = np.asarray([row.values for row in features if row.time_ns >= bounds.train_start_ns + 5_000_000_000])
            total += len(values)
            global_sum += values.sum(axis=0)
            square_sum += np.square(values).sum(axis=0)
            timestamps = np.fromiter((row.time_ns for row in features), np.int64, len(features))
            mids = np.fromiter((row.mid for row in features), np.float64, len(features))
            indexes = np.searchsorted(timestamps, prepared.times)
            moves = 10_000 * np.log(mids[indexes + horizon_steps] / mids[indexes])
            for label in range(3):
                class_moves[label].append(moves[prepared.labels == label])
        else:
            replay_files.append(book)
        print(f"{day} {split}: {len(samples):,} eligible sampled {horizon}s decisions", flush=True)
    mean = global_sum / total
    scale = np.sqrt(np.maximum(0, square_sum / total - np.square(mean)))
    scale[scale < 1e-8] = 1.0
    medians = []
    for parts in class_moves:
        moves = np.concatenate(parts)
        if not moves.size:
            raise ValueError("Cannot derive a replay projection for a missing training class")
        medians.append(float(np.median(moves)))
    prepared_splits = {
        name: TrainingArrays(
            np.concatenate([array.values for array in parts]),
            np.concatenate([array.labels for array in parts]),
            np.concatenate([array.times for array in parts]),
        )
        for name, parts in arrays.items()
    }
    return prepared_splits, replay_files, mean, scale, medians


def _split_replay(
    snapshots: list[dict[str, Any]] | list[Path],
    times: np.ndarray,
    probabilities: np.ndarray,
    bounds: Any,
    split: str,
    confidence: float,
    costs: TradingCosts,
    horizon_seconds: int,
    interval_ms: int,
) -> dict[str, Any]:
    lower, upper = {
        "validation": (bounds.validation_start_ns, bounds.validation_end_ns),
        "test": (bounds.test_start_ns, bounds.test_end_ns),
    }[split]
    probability_by_time = {
        timestamp: probability.tolist()
        for timestamp, probability in zip(times.tolist(), probabilities)
    }
    flat = [0.0, 1.0, 0.0]
    if snapshots and isinstance(snapshots[0], Path):
        files = [path for path in snapshots if lower <= _day_start_ns(path.stem) < upper]

        def rows():
            for path in files:
                reader = pq.ParquetFile(path)
                for batch in reader.iter_batches(batch_size=16_384, columns=["time_ns", "segment_id", "bids", "asks"]):
                    bid = pc.list_element(batch.column("bids"), 0)
                    ask = pc.list_element(batch.column("asks"), 0)
                    columns = (
                        batch.column("time_ns"), batch.column("segment_id"), pc.list_element(bid, 0),
                        pc.list_element(ask, 0), pc.list_element(ask, 1),
                    )
                    for stamp, segment, bid_price, ask_price, ask_size in zip(*(col.to_pylist() for col in columns)):
                        quote = {"time_ns": stamp, "segment_id": segment,
                                 "bids": [[bid_price]], "asks": [[ask_price, ask_size]]}
                        yield quote, probability_by_time.get(stamp, flat)

        count = sum(pq.ParquetFile(path).metadata.num_rows for path in files)
        return simulate_ordered(rows(), count, horizon_seconds, confidence, costs, interval_ms, close_at_utc_day_end=True)
    replay_rows = [row for row in snapshots if lower <= row["time_ns"] < upper]
    replay_probabilities = [
        probability_by_time.get(row["time_ns"], flat)
        for row in replay_rows
    ]
    return simulate(
        replay_rows,
        replay_probabilities,
        horizon_seconds,
        confidence,
        costs,
        interval_ms=interval_ms,
    )


def _day_start_ns(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) * 1_000_000_000


def train_experiment(
    data_directory: Path,
    output_directory: Path,
    horizon_seconds: int = 3,
    threshold_bps: float = 0.1,
    epochs: int = 40,
    cnn_epochs: int = 20,
    sample_stride: int = 4,
) -> dict[str, Any]:
    if sample_stride < 1:
        raise ValueError("sample stride must be positive")
    manifest_path = data_directory / "source-manifest.json"
    if not manifest_path.is_file():
        manifest_path = data_directory / "demo-manifest.json"
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    interval_ms = int(source_manifest.get("snapshot_interval_ms", 250))
    if interval_ms <= 0 or 1000 % interval_ms:
        raise ValueError("dataset snapshot interval must be a positive divisor of 1000 ms")
    projection_medians = None
    if source_manifest.get("dataset_id") and source_manifest.get("candidate_dates"):
        days = sorted(source_manifest["sample_days"])
        if len(days) < 3:
            raise ValueError("Monthly training requires at least three imported dates")
        bounds, split_days = _split_full_days(days)
        splits, snapshots, mean, scale, projection_medians = _prepare_daily_partitions(
            data_directory, days, bounds, interval_ms, horizon_seconds, threshold_bps, sample_stride,
        )
    else:
        snapshots = _read_parquet(data_directory / "books")
        trades = _read_parquet(data_directory / "trades")
        feature_rows = build_features(snapshots, trades, interval_ms=interval_ms)
        label_rows = build_labels(feature_rows, interval_ms, threshold_bps)[horizon_seconds]
        bounds, split_days = _chronological_split_by_day(feature_rows)
        splits = {
            name: _arrays(build_sequences(
                feature_rows, label_rows, horizon_seconds, name, bounds, interval_ms=interval_ms,
            )[::sample_stride])
            for name in ("train", "validation", "test")
        }
        train_feature_rows = [
            row.values for row in feature_rows
            if bounds.train_start_ns + 5_000_000_000 <= row.time_ns < bounds.train_end_ns
        ]
        if not train_feature_rows:
            raise ValueError("training split is too short for the five-second feature lookback")
        mean, scale = fit_standardizer(np.asarray(train_feature_rows))
        from .visualization import training_class_moves
        try:
            projection_medians = training_class_moves(feature_rows, {
                "horizon_seconds": horizon_seconds, "interval_ms": interval_ms,
                "threshold_bps": threshold_bps,
                "split_bounds_ns": {"train": [bounds.train_start_ns, bounds.train_end_ns]},
            })
        except ValueError:
            # A short recording may lack a class. The replay reports this explicitly.
            projection_medians = None
        del trades, feature_rows, label_rows, train_feature_rows
    if any(not len(split.times) for split in splits.values()):
        raise ValueError("dataset is too short to create nonempty train, validation, and test sequences")

    mean, scale = mean.astype(np.float32), scale.astype(np.float32)
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    y_train, y_validation, y_test = train.labels, validation.labels, test.labels
    validation_predictions = persistence_predictions(validation.values, horizon_seconds, threshold_bps)
    test_predictions = persistence_predictions(test.values, horizon_seconds, threshold_bps)
    for split in splits.values():
        np.subtract(split.values, mean, out=split.values)
        np.divide(split.values, scale, out=split.values)
    x_train, x_validation, x_test = train.values, validation.values, test.values

    output_directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "horizon_seconds": horizon_seconds,
        "threshold_bps": threshold_bps,
        "feature_names": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "class_names": ["down", "flat", "up"],
        "sequence_steps": int(x_train.shape[1]),
        "sample_stride_snapshots": sample_stride,
        "training_decision_cadence_seconds": sample_stride * interval_ms / 1000,
        "interval_ms": interval_ms,
        "data_source": source_manifest.get("source", "Local exchange recording"),
        "market": source_manifest.get("market", "unknown"),
        "dataset_id": source_manifest.get("dataset_id"),
        "inventory_complete": source_manifest.get("inventory_complete"),
        "sample_days": source_manifest.get("sample_days", []),
        "split_days": split_days,
        "coverage_note": source_manifest.get("coverage_note", ""),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "seed": 7,
        "split_bounds_ns": {
            "train": [bounds.train_start_ns, bounds.train_end_ns],
            "validation": [bounds.validation_start_ns, bounds.validation_end_ns],
            "test": [bounds.test_start_ns, bounds.test_end_ns],
        },
        "split_counts": {name: len(split.times) for name, split in splits.items()},
        "label_support": dict(Counter(int(value) for value in y_train)),
    }
    if projection_medians is not None:
        metadata["training_class_moves_bps"] = projection_medians
    results: dict[str, Any] = {"metadata": metadata, "validation": {}, "test": {}}
    majority = int(np.bincount(y_train, minlength=3).argmax())
    results["validation"]["majority"] = _prediction_metrics(y_validation, np.full(len(y_validation), majority))
    results["test"]["majority"] = _prediction_metrics(y_test, np.full(len(y_test), majority))
    results["validation"]["persistence"] = _prediction_metrics(y_validation, validation_predictions)
    results["test"]["persistence"] = _prediction_metrics(y_test, test_predictions)

    candidates: list[tuple[str, dict[str, np.ndarray] | Any, str]] = []
    for name, trainer in (("softmax", train_softmax), ("mlp", train_mlp)):
        model = trainer(x_train, y_train, epochs=epochs, seed=7)
        save_checkpoint(output_directory / name, model, {**metadata, "model": name})
        candidates.append((name, model, "numpy"))
    counts = np.bincount(y_train, minlength=3).astype(np.float64)
    balanced_weights = np.sqrt(counts.mean() / np.maximum(counts, 1.0))
    balanced_weights /= balanced_weights.mean()
    balanced_model = train_softmax(
        x_train, y_train, epochs=epochs, seed=7, class_weights=balanced_weights
    )
    save_checkpoint(
        output_directory / "softmax_balanced",
        balanced_model,
        {**metadata, "model": "softmax", "training_class_weights": balanced_weights.tolist()},
    )
    candidates.append(("softmax_balanced", balanced_model, "numpy"))
    cnn_model, torch = train_cnn(x_train, y_train, epochs=cnn_epochs, seed=7)
    save_cnn_checkpoint(output_directory / "cnn", cnn_model, {**metadata, "model": "cnn"})
    candidates.append(("cnn", cnn_model, "torch"))

    for name, model, model_type in candidates:
        if model_type == "numpy":
            validation_probabilities = predict_proba(model, x_validation)
            test_probabilities = predict_proba(model, x_test)
        else:
            def cnn_probabilities(values):
                return np.concatenate([
                    torch.softmax(model(torch.as_tensor(values[start:start + 8192])), dim=1).numpy()
                    for start in range(0, len(values), 8192)
                ])
            with torch.no_grad():
                validation_probabilities = cnn_probabilities(x_validation)
                test_probabilities = cnn_probabilities(x_test)
        results["validation"][name] = _prediction_metrics(y_validation, validation_probabilities.argmax(axis=1))
        results["test"][name] = _prediction_metrics(y_test, test_probabilities.argmax(axis=1))
        if "probabilities" not in results:
            results["probabilities"] = {}
        results["probabilities"][name] = {
            "validation": validation_probabilities,
            "test": test_probabilities,
        }

    selected_name = max(candidates, key=lambda item: results["validation"][item[0]]["macro_f1"])[0]
    results["selected_model"] = selected_name
    persistence_f1 = results["test"]["persistence"]["macro_f1"]
    for name in ("softmax", "softmax_balanced", "mlp", "cnn"):
        results["test"][name]["macro_f1_delta_vs_persistence"] = (
            results["test"][name]["macro_f1"] - persistence_f1
        )
    selected_test_predictions = results["probabilities"][selected_name]["test"].argmax(axis=1)
    block_boundaries = np.linspace(0, len(y_test), 6, dtype=int)
    results["test_time_blocks"] = [
        {
            "start_ns": int(test.times[start]),
            "end_ns": int(test.times[end - 1]),
            "metrics": _prediction_metrics(
                y_test[int(start):int(end)],
                selected_test_predictions[int(start):int(end)],
            ),
        }
        for start, end in zip(block_boundaries, block_boundaries[1:])
        if end > start
    ]
    if horizon_seconds == 3:
        ablations: dict[str, Any] = {}
        for name, indices in (
            ("price_only", list(range(6))),
            ("price_and_book", list(range(10))),
        ):
            x_train_subset = x_train[:, :, indices]
            x_validation_subset = x_validation[:, :, indices]
            x_test_subset = x_test[:, :, indices]
            model = train_softmax(x_train_subset, y_train, epochs=epochs, seed=7)
            validation_probabilities = predict_proba(model, x_validation_subset)
            test_probabilities = predict_proba(model, x_test_subset)
            subset_mean = mean[indices]
            subset_scale = scale[indices]
            ablation_metadata = {
                **metadata,
                "model": f"softmax_{name}",
                "feature_indices": indices,
                "feature_names": [FEATURE_NAMES[index] for index in indices],
                "feature_count": len(indices),
                "mean": subset_mean.tolist(),
                "scale": subset_scale.tolist(),
            }
            save_checkpoint(output_directory / f"softmax_{name}", model, ablation_metadata)
            ablations[name] = {
                "validation": _prediction_metrics(y_validation, validation_probabilities.argmax(axis=1)),
                "test": _prediction_metrics(y_test, test_probabilities.argmax(axis=1)),
            }
        results["feature_ablations"] = ablations

    validation_probabilities = results["probabilities"][selected_name]["validation"]
    thresholds = (0.4, 0.5, 0.6, 0.7, 0.8)
    validation_simulations = {
        threshold: _split_replay(
            snapshots, validation.times, validation_probabilities, bounds,
            "validation", threshold, TradingCosts(), horizon_seconds,
            interval_ms,
        )
        for threshold in thresholds
    }
    confidence = max(
        thresholds,
        key=lambda threshold: validation_simulations[threshold]["net_pnl"],
    )
    results["confidence_threshold"] = confidence
    results["validation"]["paper_trading"] = validation_simulations[confidence]
    test_probabilities = results["probabilities"][selected_name]["test"]
    validation_persistence = np.eye(3)[validation_predictions]
    test_persistence = np.eye(3)[test_predictions]
    results["validation"]["persistence_paper_trading"] = _split_replay(
        snapshots, validation.times, validation_persistence, bounds,
        "validation", confidence, TradingCosts(), horizon_seconds,
        interval_ms,
    )
    results["test"]["paper_trading_scenarios"] = {
        "baseline_costs": _split_replay(
            snapshots, test.times, test_probabilities, bounds,
            "test", confidence, TradingCosts(), horizon_seconds,
            interval_ms,
        ),
        "zero_fee_and_slippage": _split_replay(
            snapshots, test.times, test_probabilities, bounds,
            "test", confidence,
            TradingCosts(fee_rate=0.0, slippage_bps=0.0), horizon_seconds, interval_ms,
        ),
        "higher_costs_and_delay": _split_replay(
            snapshots, test.times, test_probabilities, bounds,
            "test", confidence,
            TradingCosts(fee_rate=0.002, slippage_bps=3.0, delay_ms=1_000), horizon_seconds, interval_ms,
        ),
        "persistence_baseline_costs": _split_replay(
            snapshots, test.times, test_persistence, bounds,
            "test", confidence, TradingCosts(), horizon_seconds, interval_ms,
        ),
    }
    results.pop("probabilities")
    results["comparison"] = [
        {"model": name, "validation": results["validation"][name], "test": results["test"][name]}
        for name in ("majority", "persistence", "softmax", "softmax_balanced", "mlp", "cnn")
    ]
    temporary = output_directory / "results.json.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, sort_keys=True)
    temporary.replace(output_directory / "results.json")
    return results
