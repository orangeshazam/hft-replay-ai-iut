"""Download and compact real Binance BTCUSDT L2 and trade history.

The provider publishes hourly Parquet files. This script replays each L2
message in published order, writes one-second top-10 snapshots, and aggregates
actual executions into one-second order-flow rows. Raw hourly files are
temporary and are removed after each hour has been imported.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
import heapq
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
from urllib.parse import urlencode

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard


API = "https://api.cryptohftdata.com/v1/download"
DATASET = "binance_futures"
SYMBOL = "BTCUSDT"
INTERVAL_NS = 1_000_000_000


def sample_days() -> list[str]:
    """One complete sample day per month, plus the first full start day."""
    days = [date(2025, 6, 29)]
    year, month = 2025, 7
    while (year, month) <= (2026, 12):
        days.append(date(year, month, 1))
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return [item.isoformat() for item in days]


class RateLimitedDownloader:
    def __init__(self, minimum_interval: float = 1.05):
        self.minimum_interval = minimum_interval
        self.last_request = 0.0
        self.request_count = 0
        self.downloaded_bytes = 0

    def download(self, object_path: str, destination: Path) -> bool:
        """Download a public hourly file; return False only for a 404."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            try:
                decompress_if_needed(destination)
                if pq.ParquetFile(destination).metadata.num_rows > 0:
                    return True
            except (OSError, ValueError, pa.ArrowException, zstandard.ZstdError):
                destination.unlink(missing_ok=True)

        url = f"{API}?{urlencode({'file': object_path})}"
        partial = destination.with_suffix(destination.suffix + ".part")
        for attempt in range(8):
            delay = self.minimum_interval - (time.monotonic() - self.last_request)
            if delay > 0:
                time.sleep(delay)
            self.last_request = time.monotonic()
            self.request_count += 1
            command = [
                "curl", "--silent", "--show-error", "--fail", "--location",
                "--connect-timeout", "30", "--max-time", "120",
                "--retry", "3", "--retry-delay", "2", "--retry-max-time", "240",
                "--continue-at", "-", "--output", str(partial),
                "--write-out", "%{http_code}", url,
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            status = result.stdout[-3:] if result.stdout else "000"
            if result.returncode != 0:
                if status == "404":
                    partial.unlink(missing_ok=True)
                    return False
                if status == "429":
                    partial.unlink(missing_ok=True)
                    print("Provider rate limit: pausing 60s", flush=True)
                    time.sleep(60)
                elif attempt < 7:
                    time.sleep(min(2**attempt, 30))
                else:
                    partial.unlink(missing_ok=True)
                    raise RuntimeError(f"curl failed for {object_path}: {result.stderr.strip()}")
                continue
            partial.replace(destination)
            self.downloaded_bytes += destination.stat().st_size
            try:
                decompress_if_needed(destination)
                if pq.ParquetFile(destination).metadata.num_rows == 0:
                    destination.unlink(missing_ok=True)
                    return False
                return True
            except (OSError, ValueError, pa.ArrowException, zstandard.ZstdError):
                destination.unlink(missing_ok=True)
                if attempt == 7:
                    raise
                time.sleep(min(2**attempt, 30))
        raise RuntimeError(f"could not download {object_path}")


def decompress_if_needed(path: Path) -> None:
    """The archive contains both raw Parquet and file-level Zstandard objects."""
    with path.open("rb") as stream:
        signature = stream.read(4)
    if signature == b"PAR1":
        return
    if signature != b"\x28\xb5\x2f\xfd":
        raise ValueError(f"{path.name} is not Parquet or Zstandard-compressed Parquet")
    expanded = path.with_suffix(path.suffix + ".decoded")
    try:
        with path.open("rb") as source, expanded.open("wb") as destination:
            with zstandard.ZstdDecompressor().stream_reader(source) as reader:
                shutil.copyfileobj(reader, destination, length=1024 * 1024)
        path.unlink()
        expanded.rename(path)
    except Exception:
        expanded.unlink(missing_ok=True)
        raise


class PriceSide:
    """Dynamic best-price index using a dictionary and a lazily cleaned heap."""

    def __init__(self, bids: bool):
        self.bids = bids
        self.levels: dict[float, tuple[float, int]] = {}
        self.heap: list[tuple[float, int, float]] = []
        self.version = 0

    def clear(self) -> None:
        self.levels.clear()
        self.heap.clear()
        self.version += 1

    def set(self, price: float, quantity: float) -> None:
        if quantity <= 0:
            self.levels.pop(price, None)
            return
        self.version += 1
        self.levels[price] = (quantity, self.version)
        key = -price if self.bids else price
        heapq.heappush(self.heap, (key, self.version, price))
        if len(self.heap) > max(20_000, len(self.levels) * 10):
            self.rebuild()

    def rebuild(self) -> None:
        self.heap = [
            (-price if self.bids else price, version, price)
            for price, (_, version) in self.levels.items()
        ]
        heapq.heapify(self.heap)

    def top(self, count: int = 10) -> list[list[float]]:
        selected = []
        result = []
        while self.heap and len(result) < count:
            key, version, price = heapq.heappop(self.heap)
            current = self.levels.get(price)
            if current is None or current[1] != version:
                continue
            selected.append((key, version, price))
            result.append([price, current[0]])
        for entry in selected:
            heapq.heappush(self.heap, entry)
        return result


class BookReplayer:
    def __init__(self, day: str):
        day_start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
        self.day = day
        self.day_start_ns = int(day_start.timestamp() * 1_000_000_000)
        self.day_end_ns = self.day_start_ns + 86_400 * INTERVAL_NS
        self.next_cutoff_ns = self.day_start_ns
        self.bids = PriceSide(bids=True)
        self.asks = PriceSide(bids=False)
        self.book_valid = False
        self.last_update_id: int | None = None
        self.last_book_event_ns: int | None = None
        self.segment_number = 0
        self.last_received_ns: int | None = None
        self.current_message: tuple[Any, ...] | None = None
        self.current_message_active = False
        self.snapshots: list[dict[str, Any]] = []
        self.rows_read = 0
        self.messages_read = 0
        self.sequence_gaps = 0
        self.crossed_snapshots = 0

    def invalidate(self, *, sequence_gap: bool = False) -> None:
        if self.book_valid or sequence_gap:
            self.segment_number += 1
        self.book_valid = False
        self.last_update_id = None
        self.last_book_event_ns = None
        self.bids.clear()
        self.asks.clear()
        if sequence_gap:
            self.sequence_gaps += 1

    def _emit(self, cutoff_ns: int) -> None:
        if not self.book_valid:
            return
        if self.last_book_event_ns is None or cutoff_ns - self.last_book_event_ns > 2_000_000_000:
            return
        bids = self.bids.top(10)
        asks = self.asks.top(10)
        if len(bids) < 10 or len(asks) < 10 or bids[0][0] >= asks[0][0]:
            self.crossed_snapshots += 1
            return
        self.snapshots.append({
            "product": "BTCUSDT-PERP",
            "session_id": self.day,
            "segment_id": f"{self.day}-s{self.segment_number}",
            "time_ns": cutoff_ns,
            "bids": bids,
            "asks": asks,
        })

    def _emit_before(self, timestamp_ns: int) -> None:
        while self.next_cutoff_ns < timestamp_ns and self.next_cutoff_ns < self.day_end_ns:
            self._emit(self.next_cutoff_ns)
            self.next_cutoff_ns += INTERVAL_NS

    def gap(self, start_ns: int, end_ns: int) -> None:
        self._emit_before(start_ns)
        self.invalidate()
        self.next_cutoff_ns = max(self.next_cutoff_ns, end_ns)
        self.last_received_ns = None
        self.current_message = None
        self.current_message_active = False

    def consume_hour(self, path: Path) -> None:
        columns = [
            "received_time", "event_type", "first_update_id", "final_update_id",
            "prev_final_update_id", "last_update_id", "side", "price", "quantity",
        ]
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=250_000, columns=columns):
            values = batch.to_pydict()
            for row in zip(*(values[column] for column in columns)):
                (received_ns, event_type, first_id, final_id, previous_id,
                 last_id, side, price_text, quantity_text) = row
                received_ns = int(received_ns)
                self.rows_read += 1
                if self.last_received_ns is not None and received_ns < self.last_received_ns:
                    # Preserve provider message order; do not sort on exchange event time.
                    self.current_message = None
                    self.current_message_active = False
                elif self.last_received_ns is not None and received_ns > self.last_received_ns:
                    self._emit_before(received_ns)
                self.last_received_ns = received_ns

                key = (received_ns, event_type, first_id, final_id, previous_id, last_id)
                if key != self.current_message:
                    self.current_message = key
                    self.messages_read += 1
                    self.current_message_active = False
                    if event_type == "snapshot":
                        self.bids.clear()
                        self.asks.clear()
                        self.last_update_id = int(last_id if last_id is not None else final_id or 0)
                        self.book_valid = side != "noop"
                        self.current_message_active = self.book_valid
                        self.last_book_event_ns = received_ns if self.book_valid else None
                    elif event_type == "update":
                        if self.book_valid and previous_id is not None and self.last_update_id is not None:
                            previous_id = int(previous_id)
                            first_value = int(first_id or 0)
                            final_value = int(final_id or 0)
                            contiguous = previous_id == self.last_update_id
                            bridges_snapshot = first_value <= self.last_update_id <= final_value
                            if not contiguous and not bridges_snapshot:
                                self.invalidate(sequence_gap=True)
                        if self.book_valid:
                            self.current_message_active = True
                            if final_id is not None:
                                self.last_update_id = int(final_id)
                            self.last_book_event_ns = received_ns

                if not self.current_message_active or side == "noop":
                    continue
                price = float(price_text)
                quantity = float(quantity_text)
                target = self.bids if side == "bid" else self.asks if side == "ask" else None
                if target is not None:
                    target.set(price, quantity)

    def finish(self) -> None:
        self._emit_before(self.day_end_ns)


def aggregate_trades(path: Path, bins: dict[int, dict[str, Any]]) -> int:
    parquet = pq.ParquetFile(path)
    rows_seen = 0
    columns = ["received_time", "trade_id", "price", "quantity", "is_buyer_maker", "order_type"]
    for batch in parquet.iter_batches(batch_size=250_000, columns=columns):
        values = batch.to_pydict()
        for received, trade_id, price_text, quantity_text, buyer_maker, order_type in zip(
            *(values[column] for column in columns)
        ):
            rows_seen += 1
            if order_type == "NA":
                continue
            price = float(price_text)
            quantity = float(quantity_text)
            if price <= 0 or quantity <= 0:
                continue
            received_ns = int(received)
            cutoff = ((received_ns + INTERVAL_NS - 1) // INTERVAL_NS) * INTERVAL_NS
            row = bins.get(cutoff)
            if row is None:
                row = {
                    "time_ns": cutoff,
                    "trade_id": cutoff,
                    "trade_count": 0,
                    "buy_volume": 0.0,
                    "sell_volume": 0.0,
                    "signed_size": 0.0,
                    "size": 0.0,
                    "price": price,
                }
                bins[cutoff] = row
            row["trade_count"] += 1
            row["size"] += quantity
            row["price"] = price
            if buyer_maker:
                row["sell_volume"] += quantity
                row["signed_size"] -= quantity
            else:
                row["buy_volume"] += quantity
                row["signed_size"] += quantity
    return rows_seen


def contains_snapshot(path: Path) -> bool:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=500_000, columns=["event_type"]):
        if "snapshot" in batch.column(0).to_pylist():
            return True
    return False


def write_manifest(path: Path, sessions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    imported = {key: item for key, item in sessions.items() if item.get("status") == "imported"}
    manifest = {
        "source": "CryptoHFTData hourly archive · Binance USDⓈ-M Futures",
        "source_url": "https://www.cryptohftdata.com/docs",
        "data_type": "Real historical Binance BTCUSDT perpetual L2 order book and public trades",
        "synthetic": False,
        "market": "BTCUSDT perpetual",
        "display_market": "BTCUSDT Perpetual · Binance Futures",
        "product": "BTCUSDT-PERP",
        "exchange": "Binance USDⓈ-M Futures",
        "snapshot_interval_ms": 1000,
        "max_book_age_ms": 2000,
        "book_depth": 10,
        "trade_aggregation_interval_ms": 1000,
        "trade_rows_are_aggregated": True,
        "sample_days": sorted(imported),
        "start_ns": (
            int(datetime.fromisoformat(min(imported)).replace(tzinfo=timezone.utc).timestamp() * INTERVAL_NS)
            if imported else None
        ),
        "end_ns": (
            int((datetime.fromisoformat(max(imported)).replace(tzinfo=timezone.utc) + timedelta(days=1)).timestamp() * INTERVAL_NS)
            if imported else None
        ),
        "snapshot_rows": sum(item["snapshot_rows"] for item in imported.values()),
        "trade_rows": sum(item["trade_rows"] for item in imported.values()),
        "raw_trade_rows": sum(item["raw_trade_rows"] for item in imported.values()),
        "raw_book_rows": sum(item["book_rows"] for item in imported.values()),
        "archive_bytes_downloaded": sum(item.get("archive_bytes_downloaded", 0) for item in imported.values()),
        "api_requests": sum(item.get("api_requests", 0) for item in imported.values()),
        "sessions": [sessions[key] for key in sorted(sessions)],
        "coverage_note": (
            "One full UTC sample day on the 1st of each month (plus 2025-06-29); "
            "months between samples are not represented. Hourly L2 messages were replayed "
            "in provider order and sampled into one-second top-10 books. Actual executions "
            "are aggregated by received-time second for model features and replay."
        ),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    return manifest


def download_and_import(days: list[str], output: Path, scratch: Path) -> dict[str, Any]:
    downloader = RateLimitedDownloader()
    output.mkdir(parents=True, exist_ok=True)
    (output / "books").mkdir(exist_ok=True)
    (output / "trades").mkdir(exist_ok=True)
    manifest_path = output / "source-manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    prior_sessions = {item["date"]: item for item in manifest.get("sessions", [])}
    completed = {day: item for day, item in prior_sessions.items() if item.get("status") == "imported"}
    sessions = dict(prior_sessions)

    for day in days:
        book_output = output / "books" / f"{day}.parquet"
        trade_output = output / "trades" / f"{day}.parquet"
        if day in completed and book_output.is_file() and trade_output.is_file():
            print(f"{day}: already imported; skipping", flush=True)
            continue

        print(f"{day}: starting full UTC day", flush=True)
        day_bytes_before = downloader.downloaded_bytes
        day_requests_before = downloader.request_count
        scratch_day = scratch / day
        scratch_day.mkdir(parents=True, exist_ok=True)
        replayer = BookReplayer(day)
        trade_bins: dict[int, dict[str, Any]] = {}
        raw_trade_rows = 0
        missing_book_hours: list[int] = []
        missing_trade_hours: list[int] = []

        day_start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
        prior_snapshot_hour: datetime | None = None
        prior_snapshot_file: Path | None = None
        for offset in range(1, 49):
            candidate_hour = day_start - timedelta(hours=offset)
            if candidate_hour.date() < date(2025, 6, 28):
                break
            candidate_path = scratch_day / f"warmup-{candidate_hour:%Y%m%d-%H}.parquet"
            object_path = f"{DATASET}/{candidate_hour:%Y-%m-%d}/{candidate_hour:%H}/{SYMBOL}_orderbook.parquet"
            if offset == 1 or offset % 6 == 0:
                print(f"{day}: checking for a prior book snapshot ({offset}h back)", flush=True)
            if downloader.download(object_path, candidate_path):
                if contains_snapshot(candidate_path):
                    prior_snapshot_hour = candidate_hour
                    prior_snapshot_file = candidate_path
                    print(f"{day}: found prior L2 snapshot at {candidate_hour:%Y-%m-%d %H}:00 UTC", flush=True)
                    break
                candidate_path.unlink(missing_ok=True)

        if prior_snapshot_hour is not None:
            cursor = prior_snapshot_hour
            while cursor < day_start:
                hour_start_ns = int(cursor.timestamp() * INTERVAL_NS)
                hour_end_ns = hour_start_ns + 3600 * INTERVAL_NS
                warm_path = prior_snapshot_file if cursor == prior_snapshot_hour else (
                    scratch_day / f"warmup-{cursor:%Y%m%d-%H}.parquet"
                )
                if warm_path is not None and warm_path.is_file():
                    try:
                        replayer.consume_hour(warm_path)
                    finally:
                        warm_path.unlink(missing_ok=True)
                else:
                    warm_object = f"{DATASET}/{cursor:%Y-%m-%d}/{cursor:%H}/{SYMBOL}_orderbook.parquet"
                    if downloader.download(warm_object, scratch_day / "warmup-next.parquet"):
                        warm_path = scratch_day / "warmup-next.parquet"
                        try:
                            replayer.consume_hour(warm_path)
                        finally:
                            warm_path.unlink(missing_ok=True)
                    else:
                        replayer.gap(hour_start_ns, hour_end_ns)
                cursor += timedelta(hours=1)

        for hour in range(24):
            hour_start = replayer.day_start_ns + hour * 3600 * INTERVAL_NS
            hour_end = hour_start + 3600 * INTERVAL_NS
            object_prefix = f"{DATASET}/{day}/{hour:02d}/{SYMBOL}"
            book_path = scratch_day / f"{hour:02d}-orderbook.parquet"
            if downloader.download(f"{object_prefix}_orderbook.parquet", book_path):
                try:
                    replayer.consume_hour(book_path)
                finally:
                    book_path.unlink(missing_ok=True)
            else:
                missing_book_hours.append(hour)
                replayer.gap(hour_start, hour_end)

            trade_path = scratch_day / f"{hour:02d}-trades.parquet"
            if downloader.download(f"{object_prefix}_trades.parquet", trade_path):
                try:
                    raw_trade_rows += aggregate_trades(trade_path, trade_bins)
                finally:
                    trade_path.unlink(missing_ok=True)
            else:
                missing_trade_hours.append(hour)
            print(
                f"{day} {hour:02d}:00 UTC | book rows {replayer.rows_read:,} | "
                f"snapshots {len(replayer.snapshots):,} | trades read {raw_trade_rows:,}",
                flush=True,
            )

        replayer.finish()
        segment_at_time = {row["time_ns"]: row["segment_id"] for row in replayer.snapshots}
        trades = []
        for cutoff, row in sorted(trade_bins.items()):
            segment = segment_at_time.get(cutoff)
            if segment is None:
                continue
            row.update({
                "product": "BTCUSDT-PERP",
                "session_id": day,
                "segment_id": segment,
                "received_ns": cutoff,
                "exchange_ns": cutoff,
                "aggressor_side": "buy" if row["signed_size"] >= 0 else "sell",
            })
            trades.append(row)

        if not replayer.snapshots or not trades:
            session = {
                "date": day,
                "status": "unusable_no_replayable_snapshot" if not replayer.snapshots else "unusable_no_trade_bins",
                "snapshot_rows": len(replayer.snapshots),
                "trade_rows": len(trades),
                "raw_trade_rows": raw_trade_rows,
                "book_rows": replayer.rows_read,
                "book_messages": replayer.messages_read,
                "sequence_gaps": replayer.sequence_gaps,
                "archive_bytes_downloaded": downloader.downloaded_bytes - day_bytes_before,
                "api_requests": downloader.request_count - day_requests_before,
                "missing_book_hours": missing_book_hours,
                "missing_trade_hours": missing_trade_hours,
            }
            sessions[day] = session
            write_manifest(manifest_path, sessions)
            shutil.rmtree(scratch_day, ignore_errors=True)
            print(f"{day}: skipped; no aligned replayable book/trade data", flush=True)
            continue

        book_table = pa.Table.from_pylist(replayer.snapshots)
        trade_table = pa.Table.from_pylist(trades)
        pq.write_table(book_table, book_output, compression="zstd")
        pq.write_table(trade_table, trade_output, compression="zstd")
        session = {
            "date": day,
            "status": "imported",
            "snapshot_rows": len(replayer.snapshots),
            "trade_rows": len(trades),
            "raw_trade_rows": raw_trade_rows,
            "book_rows": replayer.rows_read,
            "book_messages": replayer.messages_read,
            "sequence_gaps": replayer.sequence_gaps,
            "archive_bytes_downloaded": downloader.downloaded_bytes - day_bytes_before,
            "api_requests": downloader.request_count - day_requests_before,
            "crossed_or_shallow_cutoffs": replayer.crossed_snapshots,
            "missing_book_hours": missing_book_hours,
            "missing_trade_hours": missing_trade_hours,
            "book_bytes": book_output.stat().st_size,
            "trade_bytes": trade_output.stat().st_size,
        }
        sessions[day] = session
        write_manifest(manifest_path, sessions)
        shutil.rmtree(scratch_day, ignore_errors=True)
        print(
            f"{day}: imported {len(replayer.snapshots):,} one-second books, "
            f"{len(trades):,} trade bins; sequence gaps={replayer.sequence_gaps}",
            flush=True,
        )

    if not manifest_path.is_file():
        write_manifest(manifest_path, sessions)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/cryptohft-btcusdt"))
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp/cryptohft-btcusdt"))
    parser.add_argument("--days", nargs="+", default=sample_days())
    args = parser.parse_args()
    summary = download_and_import(args.days, args.output, args.scratch)
    print(json.dumps({
        "sample_days": len(summary["sample_days"]),
        "snapshot_rows": summary["snapshot_rows"],
        "trade_rows": summary["trade_rows"],
        "raw_trade_rows": summary["raw_trade_rows"],
        "raw_book_rows": summary["raw_book_rows"],
        "archive_bytes_downloaded": summary["archive_bytes_downloaded"],
        "api_requests": summary["api_requests"],
        "output_bytes": sum(path.stat().st_size for path in args.output.rglob("*.parquet")),
    }, indent=2))
