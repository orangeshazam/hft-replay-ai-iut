"""Import a window of Coinbase BTC-USD Tardis CSV archives for replay."""

import argparse
import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MAX_AGE = 2_000_000


def archive_rows(path: Path, end: int):
    previous = -1
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        columns = {name: index for index, name in enumerate(next(reader, ()))}
        if not columns:
            return
        timestamp, exchange, symbol = (columns[name] for name in ("local_timestamp", "exchange", "symbol"))
        for row in reader:
            if not row:
                continue
            stamp = int(row[timestamp])
            if row[exchange] != "coinbase" or row[symbol] != "BTC-USD":
                raise ValueError(f"Unexpected market in {path}")
            if stamp < previous:
                raise ValueError(f"Arrival timestamps are out of order in {path}")
            if stamp >= end:
                break
            previous = stamp
            yield stamp, row, columns


def import_window(
    source: Path, output: Path, start: int, end: int, interval_ms: int = 250,
    segment_prefix: str = "",
):
    if output.exists():
        raise ValueError("Choose a new output directory for the archived window")
    if interval_ms <= 0 or 1_000 % interval_ms:
        raise ValueError("snapshot interval must be a positive divisor of 1000 ms")
    interval = interval_ms * 1000  # microseconds
    books = archive_rows(source / "book_snapshot_25.csv.gz", end)
    pending = next(books, None)
    latest = None
    snapshots = []
    ranges = []
    for cutoff in range(start, end, interval):
        while pending and pending[0] <= cutoff:
            latest = pending
            pending = next(books, None)
        if latest is None or cutoff - latest[0] > MAX_AGE:
            continue
        _, row, columns = latest
        levels = {
            side: [[row[columns[f"{side}[{i}].{field}"]] for field in ("price", "amount")] for i in range(10)]
            for side in ("bids", "asks")
        }
        if any(not price or not size for side in levels.values() for price, size in side):
            continue
        if not 0 < float(levels["bids"][0][0]) < float(levels["asks"][0][0]):
            continue
        if not ranges or cutoff - ranges[-1][1] != interval:
            ranges.append([cutoff, cutoff])
        ranges[-1][1] = cutoff
        snapshots.append(dict(product="BTC-USD", session_id="tardis-coinbase",
                              segment_id=f"{segment_prefix}archive-{len(ranges)}", time_ns=cutoff * 1000, **levels))

    trades = []
    segment = 0
    for stamp, row, columns in archive_rows(source / "trades.csv.gz", end):
        while segment < len(ranges) and stamp > ranges[segment][1]:
            segment += 1
        if segment == len(ranges):
            break
        side = row[columns["side"]]
        if stamp < ranges[segment][0] or side not in {"buy", "sell"}:
            continue
        trades.append(dict(product="BTC-USD", session_id="tardis-coinbase",
                           segment_id=f"{segment_prefix}archive-{segment + 1}", trade_id=int(row[columns["id"]]),
                           received_ns=stamp * 1000, exchange_ns=int(row[columns["timestamp"]]) * 1000,
                           price=row[columns["price"]], size=row[columns["amount"]], aggressor_side=side))

    if not snapshots or not trades:
        raise ValueError("Window contains no usable book snapshots or trades")
    for kind, records in (("books", snapshots), ("trades", trades)):
        folder = output / kind
        folder.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(records), folder / "archive.parquet", compression="zstd")
    manifest = dict(source="Tardis.dev · Coinbase Exchange", synthetic=False,
                    market="BTC-USD", start_ns=start * 1000, end_ns=end * 1000,
                    snapshot_interval_ms=interval_ms, max_book_age_ms=2000,
                    snapshot_rows=len(snapshots), trade_rows=len(trades), segments=len(ranges),
                    archive_urls=[
                        f"https://datasets.tardis.dev/v1/coinbase/{kind}/"
                        f"{datetime.fromtimestamp(start / 1_000_000, timezone.utc).strftime('%Y/%m/%d')}/BTC-USD.csv.gz"
                        for kind in ("book_snapshot_25", "trades")
                    ])
    (output / "source-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Imported {len(snapshots):,} snapshots and {len(trades):,} trades in {len(ranges)} segments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", required=True, help="ISO 8601 start including time zone")
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--interval-ms", type=int, choices=(250, 500, 1000), default=250)
    args = parser.parse_args()
    start_time = datetime.fromisoformat(args.start)
    if start_time.utcoffset() is None or args.minutes <= 0:
        parser.error("Provide a time zone and a positive duration")
    start = int(start_time.timestamp() * 1_000_000)
    import_window(args.source, args.output, start, start + args.minutes * 60_000_000, args.interval_ms)
