"""Train and compare models on the three-month Coinbase BTC-USD archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hft.training import train_experiment


def compact_paper_result(simulation: dict) -> dict:
    keys = (
        "costs", "trade_count", "net_pnl", "max_drawdown", "fees_paid",
        "open_exposure", "equity_curve_samples",
    )
    return {key: simulation[key] for key in keys if key in simulation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/coinbase-three-months"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/coinbase-three-months"))
    parser.add_argument("--horizons", nargs="+", type=int, choices=(1, 3, 5), default=(1, 3, 5))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--cnn-epochs", type=int, default=15)
    parser.add_argument("--sample-stride", type=int, default=10)
    parser.add_argument("--threshold-bps", type=float, default=0.1)
    parser.add_argument(
        "--summarize-only", action="store_true",
        help="rebuild the compact summary from existing horizon results without training",
    )
    args = parser.parse_args()
    manifest = json.loads((args.data / "source-manifest.json").read_text(encoding="utf-8"))

    for horizon in (() if args.summarize_only else args.horizons):
        key = f"{horizon}s"
        print(f"Training {key} horizon…", flush=True)
        result = train_experiment(
            args.data,
            args.output / key,
            horizon_seconds=horizon,
            threshold_bps=args.threshold_bps,
            epochs=args.epochs,
            cnn_epochs=args.cnn_epochs,
            sample_stride=args.sample_stride,
        )
        selected = result["selected_model"]
        print(
            f"{key}: {selected}; held-out macro F1 "
            f"{result['test'][selected]['macro_f1']:.3f} vs persistence "
            f"{result['test']['persistence']['macro_f1']:.3f}",
            flush=True,
        )

    summary: dict[str, object] = {
        "data": str(args.data),
        "sample_stride_snapshots": args.sample_stride,
        "dataset_id": manifest.get("dataset_id"),
        "inventory_complete": manifest.get("inventory_complete"),
        "available_horizons": [],
        "horizons": {},
    }
    for horizon in (1, 3, 5):
        key = f"{horizon}s"
        result_path = args.output / key / "results.json"
        if not result_path.is_file():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["metadata"].get("dataset_id") != summary["dataset_id"]:
            continue
        selected = result["selected_model"]
        summary["available_horizons"].append(key)
        summary["horizons"][key] = {
            "selected_model": selected,
            "split_days": result["metadata"].get("split_days", {}),
            "split_counts": result["metadata"]["split_counts"],
            "validation": {
                "selected": result["validation"][selected],
                "persistence": result["validation"]["persistence"],
            },
            "test": {
                "selected": result["test"][selected],
                "persistence": result["test"]["persistence"],
                "paper_trading": compact_paper_result(
                    result["test"]["paper_trading_scenarios"]["baseline_costs"]
                ),
                "persistence_paper_trading": compact_paper_result(
                    result["test"]["paper_trading_scenarios"]["persistence_baseline_costs"]
                ),
            },
        }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "summary.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(f"Saved model comparison: {path}", flush=True)


if __name__ == "__main__":
    main()
