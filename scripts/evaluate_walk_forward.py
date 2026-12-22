"""Evaluate fast forecast updates using only outcomes already observed at each block boundary."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import xgboost as xgb

from train_fast_coinbase import adjust, confidence_scores, examples, prepare, score
from hft.simulation import TradingCosts
from hft.training import _split_full_days, _split_replay


HOUR_NS = 3_600_000_000_000


def predict_blocks(daily, previous_day, day, interval, horizon, threshold, threads, output=None):
    day_start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) * 1_000_000_000
    x_old, _, _, y_old = examples(daily, [previous_day], horizon, interval, 6, threshold)
    x_new, t_new, _, y_new = examples(daily, [day], horizon, interval, 2, threshold)
    x_eval, t_eval, _, y_eval = examples(daily, [day], horizon, interval, 10, threshold)
    probabilities = np.empty((len(y_eval), 3), dtype=np.float32)
    flat_probabilities = np.empty_like(probabilities)
    blocks = []
    config = {
        "tree_method": "hist", "max_depth": 5, "eta": 0.12, "min_child_weight": 40,
        "max_bin": 64, "subsample": 0.88, "colsample_bytree": 0.85,
        "nthread": threads, "reg_lambda": 7, "seed": 7,
    }
    for block in range(6):
        start = day_start + block * 4 * HOUR_NS
        end = start + 4 * HOUR_NS
        if block:
            recent = (t_new >= start - 8 * HOUR_NS) & (t_new + horizon * 1_000_000_000 < start)
            train_x = np.concatenate((x_old[::4], x_new[recent]))
            train_y = np.concatenate((y_old[::4], y_new[recent]))
        else:
            train_x, train_y = x_old, y_old
        evaluation = (t_eval >= start) & (t_eval < end)
        print(f"{day} {block * 4:02d}:00 UTC: train {len(train_y):,}; score {int(evaluation.sum()):,}", flush=True)
        matrix = xgb.DMatrix(train_x, nthread=threads)
        test = xgb.DMatrix(x_eval[evaluation], nthread=threads)
        counts = np.bincount(train_y, minlength=3)
        matrix.set_label(train_y)
        matrix.set_weight((counts.mean() / counts[train_y]) ** 0.42)
        multi = xgb.train({**config, "objective": "multi:softprob", "num_class": 3}, matrix, num_boost_round=60)
        probabilities[evaluation] = multi.predict(test)
        move_labels = (train_y != 1)
        matrix.set_label(move_labels.astype(np.int8))
        matrix.set_weight(np.ones(len(train_y), dtype=np.float32))
        move_model = xgb.train({**config, "objective": "binary:logistic"}, matrix, num_boost_round=52)
        sign_labels = (train_y[move_labels] == 2).astype(np.int8)
        sign = xgb.DMatrix(train_x[move_labels], label=sign_labels, nthread=threads)
        sign_model = xgb.train({**config, "objective": "binary:logistic"}, sign, num_boost_round=52)
        p_move, p_up = move_model.predict(test), sign_model.predict(test)
        flat_probabilities[evaluation] = np.column_stack((p_move * (1 - p_up), 1 - p_move, p_move * p_up))
        if output:
            output.mkdir(parents=True, exist_ok=True)
            for label, estimator in (("multiclass", multi), ("move", move_model), ("sign", sign_model)):
                estimator.save_model(output / f"{block}-{label}.ubj")
        blocks.append({"start_ns": start, "end_ns": end, "train_samples": len(train_y), "test_samples": int(evaluation.sum())})
    ret_index = daily[day].names.index(f"return_{horizon * 1000}")
    ret = x_eval[:, ret_index]
    baseline = np.where(ret > threshold, 2, np.where(ret < -threshold, 0, 1))
    return {"multiclass": probabilities, "two-stage": flat_probabilities}, y_eval, baseline, blocks, t_eval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/coinbase-three-months"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/coinbase-adaptive/1s"))
    parser.add_argument("--cache", type=Path, default=Path("/private/tmp/hft-fast-features"))
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    started = time.monotonic()
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data / "source-manifest.json").read_text())
    days = sorted(manifest["sample_days"])
    if len(days) != 3:
        raise ValueError("This benchmark expects the three original date partitions")
    interval = int(manifest["snapshot_interval_ms"])
    daily = {day: prepare(args.data, day, interval, args.cache) for day in days}
    validation, val_true, val_baseline, val_blocks, val_times = predict_blocks(daily, *days[:2], interval, 1, 0.1, args.threads)
    options = []
    for name, values in validation.items():
        for flat in (0.72, 0.85, 1.0, 1.15):
            adjusted = adjust(values, flat)
            options.append((score(val_true, adjusted.argmax(axis=1))["macro_f1"], name, flat))
    best, selected, multiplier = max(options, key=lambda item: item[0])
    print(f"Validation selects {selected}, flat multiplier {multiplier:g}, macro F1 {best:.4f}", flush=True)
    test, test_true, baseline, test_blocks, test_times = predict_blocks(
        daily, *days[1:], interval, 1, 0.1, args.threads, args.output / "blocks",
    )
    outputs = {name: adjust(probs, multiplier if name == selected else 1.0) for name, probs in test.items()}
    display_name = "walk_forward_xgb" if selected == "multiclass" else "walk_forward_two_stage"
    bounds, split_days = _split_full_days(days)
    _, _, train_moves, train_labels = examples(daily, days[:2], 1, interval, 6, 0.1)
    metadata = {
        "model": "xgboost_walk_forward", "feature_kind": "coinbase_microstructure",
        "feature_names": list(daily[days[0]].names), "selected_variant": selected,
        "data_source": manifest["source"], "market": manifest["market"], "dataset_id": manifest.get("dataset_id"),
        "sample_days": days, "split_days": split_days, "horizon_seconds": 1, "interval_ms": interval,
        "class_names": ["down", "flat", "up"], "sequence_steps": 1, "threshold_bps": 0.1,
        "flat_multiplier": multiplier, "walk_forward_blocks": test_blocks,
        "split_counts": {"train": len(train_labels), "validation": len(val_true), "test": len(test_true)},
        "split_bounds_ns": {name: [getattr(bounds, f"{name}_start_ns"), getattr(bounds, f"{name}_end_ns")]
                            for name in ("train", "validation", "test")},
        "evaluation_decision_cadence_seconds": 10 * interval / 1000,
        "training_class_moves_bps": [float(np.median(train_moves[train_labels == label])) for label in range(3)],
    }
    p_val = adjust(validation[selected], multiplier)
    p_test = outputs[selected]
    held_out = {display_name: score(test_true, p_test.argmax(axis=1)), "persistence": score(test_true, baseline)}
    on_validation = {display_name: score(val_true, p_val.argmax(axis=1)), "persistence": score(val_true, val_baseline)}
    previous_path = Path("artifacts/coinbase-three-months/1s/results.json")
    if previous_path.is_file():
        previous = json.loads(previous_path.read_text())
        if previous["test"]["persistence"]["confusion_matrix"] == held_out["persistence"]["confusion_matrix"]:
            held_out["previous_logistic"] = previous["test"][previous["selected_model"]]
            on_validation["previous_logistic"] = previous["validation"][previous["selected_model"]]
    books = [args.data / "books" / f"{day}.parquet" for day in days]
    confidence = max((0.50, 0.65, 0.80), key=lambda cutoff: _split_replay(
        books, val_times, p_val, bounds, "validation", cutoff, TradingCosts(), 1, interval,
    )["net_pnl"])
    held_out["paper_trading_scenarios"] = {
        "baseline_costs": _split_replay(books, test_times, p_test, bounds, "test", confidence, TradingCosts(), 1, interval),
        "persistence_baseline_costs": _split_replay(
            books, test_times, np.eye(3)[baseline], bounds, "test", confidence, TradingCosts(), 1, interval,
        ),
    }
    result = {
        "metadata": metadata,
        "horizon_seconds": 1, "threshold_bps": 0.1, "date_split": days,
        "selected_model": display_name, "selected_variant": selected, "flat_multiplier": multiplier,
        "validation_macro_f1": best, "confidence_threshold": confidence,
        "validation_blocks": val_blocks, "test_blocks": test_blocks,
        "validation": on_validation, "test": held_out,
        "other_variant_test": {name: score(test_true, p.argmax(axis=1)) for name, p in outputs.items() if name != selected},
        "selective_test": confidence_scores(p_val, p_test, test_true, baseline),
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output / f"{display_name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    part = args.output / "results.json.tmp"
    part.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    part.replace(args.output / "results.json")
    print(f"Walk-forward {selected}: full-test macro F1 {held_out[display_name]['macro_f1']:.4f} "
          f"({result['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
