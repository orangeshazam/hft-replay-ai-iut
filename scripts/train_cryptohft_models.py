"""Train and compare the 1s/3s/5s replay models on imported real data."""

from __future__ import annotations

import json
from pathlib import Path

from hft.training import train_experiment


if __name__ == "__main__":
    data = Path("data/cryptohft-btcusdt")
    artifacts = Path("artifacts/cryptohft-btcusdt")
    summary = {"data": str(data), "horizons": {}}
    for horizon in (1, 3, 5):
        print(f"Training {horizon}-second horizon…", flush=True)
        result = train_experiment(
            data,
            artifacts / f"{horizon}s",
            horizon_seconds=horizon,
            threshold_bps=0.1,
            epochs=30,
            cnn_epochs=15,
            sample_stride=10,
        )
        summary["horizons"][f"{horizon}s"] = {
            "selected_model": result["selected_model"],
            "split_days": result["metadata"].get("split_days", {}),
            "split_counts": result["metadata"]["split_counts"],
            "persistence_test": result["test"]["persistence"],
            "selected_test": result["test"][result["selected_model"]],
        }
        print(
            f"{horizon}s: selected {result['selected_model']}; "
            f"test macro F1={result['test'][result['selected_model']]['macro_f1']:.3f}; "
            f"persistence={result['test']['persistence']['macro_f1']:.3f}",
            flush=True,
        )
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved model comparison: {artifacts / 'summary.json'}", flush=True)
