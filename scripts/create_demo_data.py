"""Create clearly labeled synthetic market-shaped records for an offline UI demo."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def create_demo(output: Path, minutes: int = 15, seed: int = 17) -> None:
    if minutes < 8:
        raise ValueError("demo capture needs at least eight minutes")
    (output / "books").mkdir(parents=True, exist_ok=True)
    (output / "trades").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    base_ns = 1_798_761_600_000_000_000
    interval_ns = 250_000_000
    count = minutes * 60 * 4
    mid = 60_000.0
    trade_id = 0
    books: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []

    for index in range(count):
        seconds = index / 4
        drift = 0.006 * math.sin(seconds / 19) + 0.002 * math.sin(seconds / 3.7)
        mid += drift + rng.gauss(0, 0.045)
        center = round(mid, 2)
        timestamp = base_ns + index * interval_ns
        bids = [
            [f"{center - 0.5 - level:.2f}", f"{0.015 + rng.random() * 0.025:.6f}"]
            for level in range(10)
        ]
        asks = [
            [f"{center + 0.5 + level:.2f}", f"{0.015 + rng.random() * 0.025:.6f}"]
            for level in range(10)
        ]
        books.append({
            "product": "BTC-USD",
            "session_id": "synthetic-demo",
            "segment_id": "synthetic-segment",
            "time_ns": timestamp,
            "bids": bids,
            "asks": asks,
        })
        if index % 2 == 0:
            side = "buy" if rng.random() < 0.5 + 0.08 * math.sin(seconds / 7) else "sell"
            trades.append({
                "product": "BTC-USD",
                "session_id": "synthetic-demo",
                "segment_id": "synthetic-segment",
                "trade_id": trade_id,
                "received_ns": timestamp,
                "exchange_ns": timestamp,
                "price": f"{center:.2f}",
                "size": f"{0.001 + rng.random() * 0.008:.6f}",
                "aggressor_side": side,
            })
            trade_id += 1

    pq.write_table(pa.Table.from_pylist(books), output / "books" / "synthetic-books.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(trades), output / "trades" / "synthetic-trades.parquet", compression="zstd")
    manifest = {
        "source": "synthetic generator",
        "synthetic": True,
        "seed": seed,
        "duration_minutes": minutes,
        "snapshot_interval_ms": 250,
        "snapshot_rows": len(books),
        "trade_rows": len(trades),
    }
    (output / "demo-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created {len(books)} synthetic snapshots in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    parser.add_argument("--minutes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=17)
    arguments = parser.parse_args()
    create_demo(arguments.output, arguments.minutes, arguments.seed)
