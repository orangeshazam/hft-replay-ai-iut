"""Combine imported UTC days into the date partitions used by the Coinbase experiments."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil


def partition(inputs: list[Path], output: Path) -> None:
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    entries = []
    for source in inputs:
        manifest = json.loads((source / "source-manifest.json").read_text())
        if manifest.get("synthetic") or manifest.get("market") != "BTC-USD":
            raise ValueError(f"Expected real BTC-USD data: {source}")
        day = datetime.fromtimestamp(manifest["start_ns"] / 1e9, timezone.utc).date().isoformat()
        files = [source / kind / "archive.parquet" for kind in ("books", "trades")]
        if not all(path.is_file() for path in files):
            raise ValueError(f"Missing daily partitions: {source}")
        entries.append((day, source, manifest, files))
    entries.sort(key=lambda entry: entry[0])
    if len(entries) < 3 or len({e[0] for e in entries}) != len(entries):
        raise ValueError("Provide at least three distinct UTC days")
    if len({e[2]["snapshot_interval_ms"] for e in entries}) != 1:
        raise ValueError("Snapshot intervals must match")
    for kind in ("books", "trades"):
        (output / kind).mkdir(parents=True)
    for day, _, _, files in entries:
        for kind, path in zip(("books", "trades"), files):
            shutil.copyfile(path, output / kind / f"{day}.parquet")
    manifests = [e[2] for e in entries]
    result = {
        "source": "Tardis.dev · Coinbase Exchange", "synthetic": False,
        "market": "BTC-USD", "display_market": "BTC-USD · Coinbase spot",
        "sample_days": [e[0] for e in entries],
        "snapshot_interval_ms": manifests[0]["snapshot_interval_ms"],
        "max_book_age_ms": manifests[0]["max_book_age_ms"], "book_depth": 10,
        "snapshot_rows": sum(m["snapshot_rows"] for m in manifests),
        "trade_rows": sum(m["trade_rows"] for m in manifests),
        "segments": sum(m["segments"] for m in manifests),
        "sessions": manifests,
        "coverage_note": "Separate UTC days with gaps between sessions.",
        "archive_urls": [url for m in manifests for url in m.get("archive_urls", [])],
    }
    (output / "source-manifest.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    partition(args.inputs, args.output)
