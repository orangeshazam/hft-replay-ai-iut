"""Download matched, bounded UTC windows from the public CryptoHFTData archive.

This is a fast research sample, not a full-day or continuous archive. It keeps
each UTC date as a separate chronological session so the train/validation/test
split remains date-based.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

from download_cryptohft_data import (
    BookReplayer,
    DATASET,
    INTERVAL_NS,
    RateLimitedDownloader,
    SYMBOL,
    aggregate_trades,
    contains_snapshot,
)


def _hour_start(day: str, hour: int) -> datetime:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc) + timedelta(hours=hour)


def _object_path(timestamp: datetime, data_type: str) -> str:
    return f"{DATASET}/{timestamp:%Y-%m-%d}/{timestamp:%H}/{SYMBOL}_{data_type}.parquet"


def _save_manifest(output: Path, sessions: dict[str, dict], start_hour: int, hours: int) -> dict:
    imported = [sessions[day] for day in sorted(sessions) if sessions[day].get("status") == "imported"]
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
        "sample_days": [row["date"] for row in imported],
        "candidate_dates": len(sessions),
        "snapshot_rows": sum(row["snapshot_rows"] for row in imported),
        "trade_rows": sum(row["trade_rows"] for row in imported),
        "raw_trade_rows": sum(row["raw_trade_rows"] for row in imported),
        "raw_book_rows": sum(row["book_rows"] for row in imported),
        "archive_bytes_downloaded": sum(row["archive_bytes_downloaded"] for row in imported),
        "api_requests": sum(row["api_requests"] for row in imported),
        "start_hour_utc": start_hour,
        "window_hours": hours,
        "sessions": [sessions[day] for day in sorted(sessions)],
        "coverage_note": (
            f"Matched {hours}-hour UTC windows ({start_hour:02d}:00–"
            f"{start_hour + hours:02d}:00) on separate sample dates. "
            "This is not a full-day or continuous history. Hourly L2 messages "
            "were replayed in provider order; books are sampled at 1 second and "
            "actual trades are aggregated by received-time second."
        ),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = output / "source-manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output / "source-manifest.json")
    return manifest


def import_window(day: str, start_hour: int, hours: int, output: Path, scratch: Path,
                  downloader: RateLimitedDownloader) -> dict:
    window_start = _hour_start(day, start_hour)
    window_end = window_start + timedelta(hours=hours)
    start_ns, end_ns = int(window_start.timestamp() * INTERVAL_NS), int(window_end.timestamp() * INTERVAL_NS)
    scratch_day = scratch / day
    scratch_day.mkdir(parents=True, exist_ok=True)

    replayer = BookReplayer(day)
    replayer.next_cutoff_ns = start_ns
    replayer.day_end_ns = end_ns
    trade_bins: dict[int, dict] = {}
    raw_trade_rows = 0
    missing_book_hours: list[int] = []
    missing_trade_hours: list[int] = []
    byte_start, request_start = downloader.downloaded_bytes, downloader.request_count

    # A preceding full snapshot is required to reconstruct the book at window start.
    prior_hour = None
    prior_path = None
    for offset in range(1, 49):
        candidate = window_start - timedelta(hours=offset)
        path = scratch_day / f"warmup-{candidate:%Y%m%d-%H}.parquet"
        if downloader.download(_object_path(candidate, "orderbook"), path):
            if contains_snapshot(path):
                prior_hour, prior_path = candidate, path
                break
            path.unlink(missing_ok=True)
        if candidate < datetime(2025, 6, 28, tzinfo=timezone.utc):
            break
    if prior_hour is None:
        # A checkpoint may be present inside the requested window even when
        # the preceding 48 hours contain none. Starting with an empty book is
        # safe: BookReplayer ignores deltas until it sees an in-window
        # snapshot, so the usable session simply begins at that checkpoint.
        print(
            f"{day} {start_hour:02d}:00 UTC: no checkpoint in prior 48h; "
            "starting clean and waiting for an in-window snapshot",
            flush=True,
        )
    else:
        cursor = prior_hour
        while cursor < window_start:
            path = prior_path if cursor == prior_hour else scratch_day / f"warmup-{cursor:%Y%m%d-%H}.parquet"
            if path is None or not path.is_file():
                if not downloader.download(_object_path(cursor, "orderbook"), path):
                    replayer.gap(int(cursor.timestamp() * INTERVAL_NS), int((cursor + timedelta(hours=1)).timestamp() * INTERVAL_NS))
                    cursor += timedelta(hours=1)
                    continue
            try:
                replayer.consume_hour(path)
            finally:
                path.unlink(missing_ok=True)
            cursor += timedelta(hours=1)

    for hour in range(start_hour, start_hour + hours):
        timestamp = _hour_start(day, hour)
        hour_start_ns = int(timestamp.timestamp() * INTERVAL_NS)
        hour_end_ns = hour_start_ns + 3600 * INTERVAL_NS
        book_path = scratch_day / f"{hour:02d}-orderbook.parquet"
        if downloader.download(_object_path(timestamp, "orderbook"), book_path):
            try:
                replayer.consume_hour(book_path)
            finally:
                book_path.unlink(missing_ok=True)
        else:
            missing_book_hours.append(hour)
            replayer.gap(hour_start_ns, hour_end_ns)

        trade_path = scratch_day / f"{hour:02d}-trades.parquet"
        if downloader.download(_object_path(timestamp, "trades"), trade_path):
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
        shutil.rmtree(scratch_day, ignore_errors=True)
        return {
            "date": day, "status": "unusable_no_aligned_book_trade_data",
            "snapshot_rows": len(replayer.snapshots), "trade_rows": len(trades),
            "raw_trade_rows": raw_trade_rows, "book_rows": replayer.rows_read,
            "sequence_gaps": replayer.sequence_gaps,
            "archive_bytes_downloaded": downloader.downloaded_bytes - byte_start,
            "api_requests": downloader.request_count - request_start,
            "missing_book_hours": missing_book_hours, "missing_trade_hours": missing_trade_hours,
        }

    output.mkdir(parents=True, exist_ok=True)
    (output / "books").mkdir(exist_ok=True)
    (output / "trades").mkdir(exist_ok=True)
    book_output, trade_output = output / "books" / f"{day}.parquet", output / "trades" / f"{day}.parquet"
    pq.write_table(pa.Table.from_pylist(replayer.snapshots), book_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(trades), trade_output, compression="zstd")
    shutil.rmtree(scratch_day, ignore_errors=True)
    return {
        "date": day, "status": "imported", "window_start_ns": start_ns, "window_end_ns": end_ns,
        "snapshot_rows": len(replayer.snapshots), "trade_rows": len(trades),
        "raw_trade_rows": raw_trade_rows, "book_rows": replayer.rows_read,
        "book_messages": replayer.messages_read, "sequence_gaps": replayer.sequence_gaps,
        "archive_bytes_downloaded": downloader.downloaded_bytes - byte_start,
        "api_requests": downloader.request_count - request_start,
        "crossed_or_shallow_cutoffs": replayer.crossed_snapshots,
        "missing_book_hours": missing_book_hours, "missing_trade_hours": missing_trade_hours,
        "book_bytes": book_output.stat().st_size, "trade_bytes": trade_output.stat().st_size,
        "start_ns": replayer.snapshots[0]["time_ns"],
        "end_ns": replayer.snapshots[-1]["time_ns"] + INTERVAL_NS,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/cryptohft-windows"))
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp/cryptohft-windows"))
    parser.add_argument("--days", nargs="+", default=[
        "2025-06-29", "2025-09-01", "2025-12-01", "2026-03-01", "2026-07-01", "2026-11-01",
    ])
    parser.add_argument("--start-hour", type=int, default=12)
    parser.add_argument("--hours", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.start_hour < 24 or args.hours < 1 or args.start_hour + args.hours > 24:
        parser.error("the UTC window must fit inside one day")
    if len(args.days) < 3:
        parser.error("at least three separate dates are required for train/validation/test")
    if args.days != sorted(set(args.days)):
        parser.error("sample dates must be unique and chronological")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    prior = {}
    manifest_path = output / "source-manifest.json"
    if manifest_path.is_file():
        try:
            prior = {row["date"]: row for row in json.loads(manifest_path.read_text()).get("sessions", [])}
        except (OSError, json.JSONDecodeError, KeyError):
            prior = {}

    downloader = RateLimitedDownloader()
    sessions = dict(prior)
    for day in args.days:
        book, trade = output / "books" / f"{day}.parquet", output / "trades" / f"{day}.parquet"
        existing = sessions.get(day, {})
        if (existing.get("status") == "imported" and existing.get("window_start_ns") == int(_hour_start(day, args.start_hour).timestamp() * INTERVAL_NS)
                and existing.get("window_end_ns") == int((_hour_start(day, args.start_hour) + timedelta(hours=args.hours)).timestamp() * INTERVAL_NS)
                and book.is_file() and trade.is_file()):
            print(f"{day}: matching window already imported", flush=True)
            continue
        print(f"{day}: importing {args.start_hour:02d}:00–{args.start_hour + args.hours:02d}:00 UTC", flush=True)
        byte_start, request_start = downloader.downloaded_bytes, downloader.request_count
        try:
            sessions[day] = import_window(day, args.start_hour, args.hours, output, args.scratch, downloader)
        except Exception as exc:
            shutil.rmtree(args.scratch / day, ignore_errors=True)
            sessions[day] = {
                "date": day, "status": "download_or_import_error", "error": str(exc),
                "archive_bytes_downloaded": downloader.downloaded_bytes - byte_start,
                "api_requests": downloader.request_count - request_start,
            }
            print(f"{day}: import failed; continuing with next candidate ({exc})", flush=True)
        _save_manifest(output, sessions, args.start_hour, args.hours)
        row = sessions[day]
        print(
            f"{day}: {row['status']} | {row.get('snapshot_rows', 0):,} books | "
            f"{row.get('trade_rows', 0):,} trade bins",
            flush=True,
        )

    manifest = _save_manifest(output, sessions, args.start_hour, args.hours)
    print(json.dumps({
        "imported_days": len(manifest["sample_days"]), "snapshot_rows": manifest["snapshot_rows"],
        "trade_rows": manifest["trade_rows"], "api_requests": manifest["api_requests"],
        "downloaded_bytes": manifest["archive_bytes_downloaded"],
    }, indent=2))
    return 0 if len(manifest["sample_days"]) == len(args.days) else 1


if __name__ == "__main__":
    raise SystemExit(main())
