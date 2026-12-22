"""Compare fast tree candidates on chronological Coinbase dates and export live replay weights."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hft.microstructure import MarketFeatures, direction_examples, read_features
from hft.models import classification_metrics
from hft.simulation import TradingCosts
from hft.training import _split_full_days, _split_replay


FEATURE_CODE_ID = hashlib.sha256((Path(__file__).resolve().parents[1] / "hft/microstructure.py").read_bytes()).hexdigest()


def score(actual, predicted):
    return classification_metrics(actual, predicted)


def adjust(probabilities, flat_multiplier):
    adjusted = probabilities * np.array([1.0, flat_multiplier, 1.0], dtype=np.float32)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def prepare(root, day, interval_ms, cache):
    file = cache / f"{day}.npz" if cache else None
    book, trades = (root / kind / f"{day}.parquet" for kind in ("books", "trades"))
    signature = [FEATURE_CODE_ID, str(book.resolve()), str(trades.resolve()), str(interval_ms),
                 str(book.stat().st_mtime_ns), str(trades.stat().st_mtime_ns)]
    if file and file.is_file():
        with np.load(file, allow_pickle=False) as data:
            if data["signature"].tolist() == signature:
                return MarketFeatures(data["time_ns"], data["mid"], data["segment_start"],
                                      data["values"], tuple(data["names"]))
    features = read_features(book, trades, interval_ms)
    if file:
        np.savez(file, signature=signature, time_ns=features.time_ns, mid=features.mid,
                 segment_start=features.segment_start, values=features.values, names=features.names)
    return features


def examples(daily, dates, horizon, interval, stride, threshold):
    arrays = []
    for day in dates:
        features = daily[day]
        rows, moves, labels = direction_examples(features, horizon, interval, threshold, stride)
        arrays.append((features.values[rows], features.time_ns[rows], moves, labels))
    return tuple(np.concatenate(columns) for columns in zip(*arrays))


def confidence_scores(validation, test, truth, baseline):
    y_val, p_val = validation.argmax(axis=1), validation.max(axis=1)
    y_test, p_test = test.argmax(axis=1), test.max(axis=1)
    reports = []
    for target in (0.50, 0.25, 0.10, 0.05, 0.02, 0.01):
        cutoffs = np.array([
            np.quantile(p_val[y_val == label], 1 - target) if np.any(y_val == label) else np.inf
            for label in range(3)
        ])
        keep = p_test >= cutoffs[y_test]
        reports.append({
            "validation_target_coverage": target, "confidence_cutoffs_by_prediction": [
                float(cutoff) if np.isfinite(cutoff) else None for cutoff in cutoffs
            ],
            "test_coverage": float(keep.mean()), "test_rows": int(keep.sum()),
            "metrics": score(truth[keep], y_test[keep]) if keep.any() else None,
            "persistence_on_same_rows": score(truth[keep], baseline[keep]) if keep.any() else None,
        })
    return reports


def run_horizon(daily, dates, data, out, horizon, interval, args, manifest):
    start_time = time.monotonic()
    bounds, split_dates = _split_full_days(dates)
    date_pairs = {
        name: [d for d in dates if limits[0] <= d <= limits[1]]
        for name, limits in split_dates.items()
    }
    x_train, _, train_moves, y_train = examples(
        daily, date_pairs["train"], horizon, interval, args.train_stride, args.threshold_bps,
    )
    x_val, t_val, _, y_val = examples(
        daily, date_pairs["validation"], horizon, interval, args.eval_stride, args.threshold_bps,
    )
    x_test, t_test, _, y_test = examples(
        daily, date_pairs["test"], horizon, interval, args.eval_stride, args.threshold_bps,
    )
    names = next(iter(daily.values())).names
    d_val = xgb.DMatrix(x_val, nthread=args.threads)
    d_test = xgb.DMatrix(x_test, nthread=args.threads)
    counts = np.bincount(y_train, minlength=3)
    estimators = {}
    validation = {}
    evaluations = {}
    params = {
        "tree_method": "hist", "objective": "multi:softprob", "num_class": 3,
        "eta": 0.09, "subsample": 0.82, "colsample_bytree": 0.82, "max_bin": 80,
        "min_child_weight": 35, "reg_lambda": 6, "nthread": args.threads, "seed": 7,
    }
    for name, depth, power in (("xgb_shallow", 4, 0.42), ("xgb_depth", 6, 0.56)):
        print(f"{horizon}s {name}: fitting on {len(y_train):,} decisions", flush=True)
        weight = np.power(counts.mean() / counts[y_train], power)
        matrix = xgb.DMatrix(x_train, label=y_train, weight=weight, nthread=args.threads)
        model = xgb.train({**params, "max_depth": depth}, matrix, num_boost_round=args.rounds)
        p_val = model.predict(d_val)
        calibration = max(
            ((score(y_val, adjust(p_val, weight_flat).argmax(axis=1))["macro_f1"], weight_flat)
             for weight_flat in (0.85, 1.0, 1.15)),
            key=lambda item: item[0],
        )
        validation[name] = score(y_val, adjust(p_val, calibration[1]).argmax(axis=1))
        estimators[name] = model, calibration[1], adjust(p_val, calibration[1])
        print(f"{horizon}s {name}: validation F1 {calibration[0]:.4f}", flush=True)

    selected = max(estimators, key=lambda name: validation[name]["macro_f1"])
    ret = names.index(f"return_{horizon * 1000}")
    into_class = lambda vals: np.where(vals > args.threshold_bps, 2, np.where(vals < -args.threshold_bps, 0, 1))
    persistence_val = into_class(x_val[:, ret])
    persistence_test = into_class(x_test[:, ret])
    validation["persistence"] = score(y_val, persistence_val)
    evaluations["persistence"] = score(y_test, persistence_test)
    for name, (model, weight_flat, _) in estimators.items():
        evaluations[name] = score(y_test, adjust(model.predict(d_test), weight_flat).argmax(axis=1))
    model, weight_flat, p_val = estimators[selected]
    p_test = adjust(model.predict(d_test), weight_flat)
    previous = Path("artifacts/coinbase-three-months") / f"{horizon}s" / "results.json"
    if previous.is_file():
        previous_result = json.loads(previous.read_text(encoding="utf-8"))
        if previous_result["test"]["persistence"]["confusion_matrix"] == evaluations["persistence"]["confusion_matrix"]:
            previous_model = previous_result["selected_model"]
            evaluations["previous_logistic"] = previous_result["test"][previous_model]
            validation["previous_logistic"] = previous_result["validation"][previous_model]

    metadata = {
        "model": "xgboost",
        "feature_kind": (
            "coinbase_microstructure" if "coinbase" in manifest.get("market", "").lower()
            else "market_microstructure"
        ),
        "feature_names": list(names),
        "horizon_seconds": horizon, "class_names": ["down", "flat", "up"], "interval_ms": interval,
        "threshold_bps": args.threshold_bps, "sequence_steps": 1, "flat_multiplier": weight_flat,
        "data_source": manifest["source"], "market": manifest["market"], "dataset_id": manifest.get("dataset_id"),
        "sample_days": dates, "split_days": split_dates,
        "split_counts": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "split_bounds_ns": {
            "train": [bounds.train_start_ns, bounds.train_end_ns],
            "validation": [bounds.validation_start_ns, bounds.validation_end_ns],
            "test": [bounds.test_start_ns, bounds.test_end_ns],
        },
        "training_decision_cadence_seconds": args.train_stride * interval / 1000,
        "evaluation_decision_cadence_seconds": args.eval_stride * interval / 1000,
        "training_class_moves_bps": [float(np.median(train_moves[y_train == label])) for label in range(3)],
        "label_support": dict(Counter(int(x) for x in y_train)),
    }
    selective = confidence_scores(p_val, p_test, y_test, persistence_test)
    results = {
        "metadata": metadata, "selected_model": selected, "validation": validation, "test": evaluations,
        "selective_test": selective,
        "comparison": [
            {"model": name, "validation": validation[name], "test": evaluation}
            for name, evaluation in evaluations.items()
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(out / f"{selected}.ubj")
    (out / f"{selected}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{horizon}s {selected}: held-out F1 {evaluations[selected]['macro_f1']:.4f}; "
          f"persistence {evaluations['persistence']['macro_f1']:.4f}", flush=True)
    if not args.skip_paper:
        replay_files = [data / "books" / f"{day}.parquet" for day in dates]
        candidates = (0.50, 0.70, 0.85)
        confidence = max(candidates, key=lambda cutoff: _split_replay(
            replay_files, t_val, p_val, bounds, "validation", cutoff, TradingCosts(), horizon, interval,
        )["net_pnl"])
        results["confidence_threshold"] = confidence
        evaluations["paper_trading_scenarios"] = {
            "baseline_costs": _split_replay(
                replay_files, t_test, p_test, bounds, "test", confidence, TradingCosts(), horizon, interval,
            ),
            "persistence_baseline_costs": _split_replay(
                replay_files, t_test, np.eye(3)[persistence_test], bounds, "test", confidence, TradingCosts(),
                horizon, interval,
            ),
        }
    results["elapsed_seconds"] = time.monotonic() - start_time
    part = out / "results.json.tmp"
    part.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    part.replace(out / "results.json")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/coinbase-three-months"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/coinbase-fast"))
    parser.add_argument("--horizons", type=int, choices=(1, 3, 5), nargs="+", default=(1, 3, 5))
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--train-stride", type=int, default=3)
    parser.add_argument("--eval-stride", type=int, default=10)
    parser.add_argument("--threshold-bps", type=float, default=0.1)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--skip-paper", action="store_true")
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data / "source-manifest.json").read_text())
    dates = sorted(manifest["sample_days"])
    interval = int(manifest["snapshot_interval_ms"])
    daily = {}
    for day in dates:
        since = time.monotonic()
        daily[day] = prepare(args.data, day, interval, args.cache)
        print(f"{day}: {len(daily[day].time_ns):,} feature rows ({time.monotonic() - since:.1f}s)", flush=True)
    for horizon in args.horizons:
        run_horizon(daily, dates, args.data, args.output / f"{horizon}s", horizon, interval, args, manifest)


if __name__ == "__main__":
    main()
