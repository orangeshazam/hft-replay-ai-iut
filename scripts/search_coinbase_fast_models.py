"""Validation-only XGBoost sweep on the existing real Coinbase sample."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/coinbase-three-months"
CANDIDATES = ROOT / "artifacts/coinbase-fast-candidates"
FINAL = ROOT / "artifacts/coinbase-fast-selected"
CACHE = Path("/private/tmp/hft-fast-features")
GRID = [(stride, rounds) for stride in (1, 3, 6) for rounds in (60, 120)]


def run(stride: int, rounds: int, horizons: tuple[int, ...], output: Path, paper: bool) -> int:
    command = [
        sys.executable, str(ROOT / "scripts/train_fast_coinbase.py"),
        "--data", str(DATA), "--output", str(output),
        "--horizons", *(str(horizon) for horizon in horizons),
        "--threshold-bps", "0.1", "--rounds", str(rounds), "--threads", "5",
        "--train-stride", str(stride), "--eval-stride", "10", "--cache", str(CACHE),
    ]
    if not paper:
        command.append("--skip-paper")
    log = output / "training.log"
    output.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        return subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode


def active_dashboard_url() -> str | None:
    try:
        with urlopen("http://127.0.0.1:8503/_stcore/health", timeout=2):
            return "http://127.0.0.1:8503"
    except Exception:
        return None


def main() -> int:
    started = time.monotonic()
    candidate_rows = []
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    for stride, rounds in GRID:
        output = CANDIDATES / f"stride-{stride}-rounds-{rounds}"
        print(f"Candidate: train_stride={stride}, rounds={rounds}", flush=True)
        status = run(stride, rounds, (1,), output, paper=False)
        result_path = output / "1s/results.json"
        if status or not result_path.is_file():
            candidate_rows.append({"train_stride": stride, "rounds": rounds, "status": "failed"})
            print(f"Candidate failed; see {output / 'training.log'}", flush=True)
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        selected = result["selected_model"]
        candidate_rows.append({
            "train_stride": stride,
            "rounds": rounds,
            "status": "complete",
            "selected_model": selected,
            "validation_macro_f1": result["validation"][selected]["macro_f1"],
        })
        print(f"Validation macro F1: {candidate_rows[-1]['validation_macro_f1']:.4f}", flush=True)

    completed = [row for row in candidate_rows if row["status"] == "complete"]
    if not completed:
        raise RuntimeError("No model completed; inspect candidate logs")
    selected = max(completed, key=lambda row: row["validation_macro_f1"])
    FINAL.mkdir(parents=True, exist_ok=True)
    (FINAL / "selection.json").write_text(json.dumps({
        "selection_rule": "highest validation macro F1; test data excluded from selection",
        "label_threshold_bps": 0.1,
        "grid": GRID,
        "candidates": candidate_rows,
        "selected": selected,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"Selected on validation: stride={selected['train_stride']}, rounds={selected['rounds']}", flush=True)
    if run(selected["train_stride"], selected["rounds"], (1, 3, 5), FINAL, paper=True):
        raise RuntimeError("Final model run failed; inspect artifacts/coinbase-fast-selected/training.log")

    final_results = {}
    for horizon in (1, 3, 5):
        results = json.loads((FINAL / f"{horizon}s/results.json").read_text(encoding="utf-8"))
        model = results["selected_model"]
        final_results[f"{horizon}s"] = {
            "selected_model": model,
            "validation_macro_f1": results["validation"][model]["macro_f1"],
            "test": results["test"][model],
            "persistence_test": results["test"]["persistence"],
            "test_rows": results["metadata"]["split_counts"]["test"],
        }
    summary = {
        "status": "complete",
        "selection": selected,
        "data": "data/coinbase-three-months",
        "market": "Coinbase BTC-USD spot",
        "sample_days": ["2025-06-01", "2025-07-01", "2025-08-01"],
        "test_was_used_for_selection": False,
        "target_macro_f1": 0.70,
        "target_met_on_any_full_test_horizon": any(row["test"]["macro_f1"] >= 0.70 for row in final_results.values()),
        "results": final_results,
        "active_dashboard_url": active_dashboard_url(),
        "elapsed_seconds": time.monotonic() - started,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = FINAL / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temporary, FINAL / "summary.json")
    print(json.dumps({
        "selected": selected,
        "test_macro_f1": {key: value["test"]["macro_f1"] for key, value in final_results.items()},
        "target_met": summary["target_met_on_any_full_test_horizon"],
        "dashboard": summary["active_dashboard_url"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
