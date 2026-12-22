"""Merge independently imported Tardis days without joining market sessions."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def merge_archives(inputs: list[Path], output: Path) -> None:
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if len(inputs) < 2:
        raise ValueError("provide at least two daily archive directories")
    manifests = []
    for directory in sorted(inputs):
        manifest = json.loads((directory / "source-manifest.json").read_text(encoding="utf-8"))
        if manifest.get("synthetic") or manifest.get("market") != "BTC-USD":
            raise ValueError(f"unexpected or synthetic source in {directory}")
        manifests.append((directory, manifest))
    manifests.sort(key=lambda entry: entry[1]["start_ns"])
    snapshot_tables = []
    trade_tables = []
    for directory, manifest in manifests:
        day = datetime.fromtimestamp(manifest["start_ns"] / 1e9, timezone.utc).strftime("%Y-%m-%d")
        prefix = f"{day}/"
        for file in sorted((directory / "books").glob("*.parquet")):
            table = pq.read_table(file)
            field = table.schema.get_field_index("segment_id")
            segments = pa.array([prefix + value.as_py() for value in table.column(field)])
            snapshot_tables.append(table.set_column(field, "segment_id", segments))
        for file in sorted((directory / "trades").glob("*.parquet")):
            table = pq.read_table(file)
            field = table.schema.get_field_index("segment_id")
            segments = pa.array([prefix + value.as_py() for value in table.column(field)])
            trade_tables.append(table.set_column(field, "segment_id", segments))

    (output / "books").mkdir(parents=True)
    (output / "trades").mkdir(parents=True)
    pq.write_table(pa.concat_tables(snapshot_tables), output / "books" / "snapshots.parquet", compression="zstd")
    pq.write_table(pa.concat_tables(trade_tables), output / "trades" / "trades.parquet", compression="zstd")
    all_manifests = [manifest for _, manifest in manifests]
    combined = {
        "source": "Tardis.dev · Coinbase Exchange",
        "synthetic": False,
        "market": "BTC-USD",
        "start_ns": min(value["start_ns"] for value in all_manifests),
        "end_ns": max(value["end_ns"] for value in all_manifests),
        "snapshot_interval_ms": all_manifests[0]["snapshot_interval_ms"],
        "max_book_age_ms": all_manifests[0]["max_book_age_ms"],
        "snapshot_rows": sum(value["snapshot_rows"] for value in all_manifests),
        "trade_rows": sum(value["trade_rows"] for value in all_manifests),
        "segments": sum(value["segments"] for value in all_manifests),
        "sample_days": [
            datetime.fromtimestamp(value["start_ns"] / 1e9, timezone.utc).strftime("%Y-%m-%d")
            for value in all_manifests
        ],
        "sessions": all_manifests,
        "archive_urls": [url for value in all_manifests for url in value.get("archive_urls", [])],
    }
    (output / "source-manifest.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Merged {len(all_manifests)} daily sessions: {combined['snapshot_rows']:,} book snapshots, "
          f"{combined['trade_rows']:,} trades")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    merge_archives(args.inputs, args.output)
