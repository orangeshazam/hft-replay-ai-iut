"""Wait for bounded real-data imports, select on validation, train, and start replay."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DAYS = [
    "2025-06-29", "2025-07-01", "2025-08-01", "2025-09-01", "2025-12-01",
    "2026-03-01", "2026-07-01", "2026-08-01", "2026-09-01", "2026-09-20",
]
THRESHOLDS_BPS = (0.05, 0.10, 0.20)
HORIZONS = (1, 3, 5)


def read_manifest(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def wait_for_imports(data: Path, timeout_hours: float) -> dict:
    manifest_path = data / "source-manifest.json"
    expected = set(EXPECTED_DAYS)
    deadline = time.monotonic() + timeout_hours * 3600
    last_status = None
    while time.monotonic() < deadline:
        manifest = read_manifest(manifest_path)
        sessions = {row.get("date"): row for row in manifest.get("sessions", [])}
        imported = manifest.get("sample_days", [])
        status = (len(expected.intersection(sessions)), len(imported))
        if status != last_status:
            print(f"Import progress: {status[0]}/{len(expected)} candidates recorded; {status[1]} usable sessions", flush=True)
            last_status = status
        if expected.issubset(sessions):
            return manifest
        time.sleep(30)
    return read_manifest(manifest_path)


def run_candidate(data: Path, output: Path, cache: Path, threshold: float, threads: int, rounds: int) -> Path:
    tag = f"bps_{threshold:.2f}".replace(".", "p")
    destination = output / "candidates" / tag
    destination.mkdir(parents=True, exist_ok=True)
    log = destination / "training.log"
    command = [
        sys.executable, str(ROOT / "scripts/train_fast_coinbase.py"),
        "--data", str(data), "--output", str(destination),
        "--horizons", *(str(value) for value in HORIZONS),
        "--threshold-bps", str(threshold), "--rounds", str(rounds),
        "--threads", str(threads), "--train-stride", "2", "--eval-stride", "10",
        "--cache", str(cache), "--skip-paper",
    ]
    print(f"Training candidate threshold={threshold:g} bps", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        print(f"Candidate {threshold:g} bps failed; see {log}", flush=True)
    return destination


def best_threshold_by_validation(candidate_dirs: list[Path], horizon: int) -> tuple[float, dict]:
    best = None
    best_result = None
    for directory in candidate_dirs:
        path = directory / f"{horizon}s" / "results.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        model = result["selected_model"]
        validation_f1 = result["validation"][model]["macro_f1"]
        threshold = float(result["metadata"]["threshold_bps"])
        if best is None or validation_f1 > best:
            best = validation_f1
            best_result = (threshold, result)
    if best_result is None:
        raise RuntimeError(f"No completed candidate for {horizon}s horizon")
    return best_result


def train_selected(data: Path, output: Path, cache: Path, threshold: float,
                   horizon: int, threads: int, rounds: int) -> dict:
    command = [
        sys.executable, str(ROOT / "scripts/train_fast_coinbase.py"),
        "--data", str(data), "--output", str(output), "--horizons", str(horizon),
        "--threshold-bps", str(threshold), "--rounds", str(rounds),
        "--threads", str(threads), "--train-stride", "2", "--eval-stride", "10",
        "--cache", str(cache),
    ]
    print(f"Final {horizon}s fit using validation-selected threshold={threshold:g} bps", flush=True)
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        raise RuntimeError(f"Final training failed for {horizon}s (exit {result.returncode})")
    return json.loads((output / f"{horizon}s" / "results.json").read_text(encoding="utf-8"))


def start_dashboard(data: Path, artifacts: Path, log_path: Path) -> bool:
    try:
        with urlopen("http://127.0.0.1:8504/_stcore/health", timeout=2):
            return False
    except Exception:
        pass
    env = os.environ.copy()
    env["HFT_DATA_DIR"] = str(data.resolve())
    env["HFT_ARTIFACTS_DIR"] = str(artifacts.resolve())
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1",
             "--server.port", "8504", "--browser.gatherUsageStats", "false"],
            cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/cryptohft-windows")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/cryptohft-windows-xgb")
    parser.add_argument("--cache", type=Path, default=Path("/private/tmp/hft-cryptohft-features"))
    parser.add_argument("--wait-hours", type=float, default=5.5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=90)
    args = parser.parse_args()
    started = time.monotonic()
    manifest = wait_for_imports(args.data, args.wait_hours)
    days = sorted(manifest.get("sample_days", []))
    if len(days) < 3:
        args.output.mkdir(parents=True, exist_ok=True)
        status = {
            "status": "insufficient_sessions_for_chronological_test",
            "expected_candidates": EXPECTED_DAYS,
            "sessions": manifest.get("sessions", []),
            "sample_days": days,
            "required_sessions": 3,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (args.output / "overnight-status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"Stopped without training: only {len(days)} usable dates; at least 3 are needed.", flush=True)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    candidate_dirs = []
    for threshold in THRESHOLDS_BPS:
        candidate_dirs.append(run_candidate(args.data, args.output, args.cache, threshold, args.threads, args.rounds))

    final_results = {}
    choices = {}
    for horizon in HORIZONS:
        threshold, candidate = best_threshold_by_validation(candidate_dirs, horizon)
        choices[f"{horizon}s"] = {
            "threshold_bps": threshold,
            "validation_macro_f1": candidate["validation"][candidate["selected_model"]]["macro_f1"],
            "candidate_model": candidate["selected_model"],
        }
        final_results[f"{horizon}s"] = train_selected(
            args.data, args.output, args.cache, threshold, horizon, args.threads, args.rounds,
        )

    summary = {
        "status": "complete",
        "objective": "maximize validation macro F1; final test kept held out",
        "target_macro_f1": 0.70,
        "threshold_selection": choices,
        "data": str(args.data),
        "sample_days": days,
        "snapshot_rows": manifest.get("snapshot_rows"),
        "trade_rows": manifest.get("trade_rows"),
        "archive_bytes_downloaded": manifest.get("archive_bytes_downloaded"),
        "test_results": {
            key: result["test"][result["selected_model"]] for key, result in final_results.items()
        },
        "target_met_on_any_full_test_horizon": any(
            result["test"][result["selected_model"]]["macro_f1"] >= 0.70
            for result in final_results.values()
        ),
        "limitations": [
            "Binance USDⓈ-M Futures data is a separate market from the Coinbase spot model.",
            "The sample consists of bounded UTC windows on separate dates, not continuous history.",
            "Thresholds and model family were selected using validation only; the chronological test was not used to select them.",
        ],
        "elapsed_seconds": time.monotonic() - started,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    temp = args.output / "summary.json.tmp"
    temp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temp, args.output / "summary.json")
    launched = start_dashboard(args.data, args.output, args.output / "dashboard.log")
    summary["dashboard_started_on_8504"] = launched
    temp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temp, args.output / "summary.json")
    print(json.dumps({
        "sample_days": days,
        "threshold_selection": choices,
        "test_macro_f1": {key: value["macro_f1"] for key, value in summary["test_results"].items()},
        "target_met": summary["target_met_on_any_full_test_horizon"],
        "dashboard": "http://127.0.0.1:8504" if launched else "port 8504 already responded",
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
