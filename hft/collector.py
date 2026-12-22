"""Public Coinbase Exchange capture with UTC snapshots and recoverable segments."""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import logging
import signal
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from websockets.asyncio.client import connect

from .schema import BookSnapshot, RawEvent, Trade

LOG = logging.getLogger(__name__)


def exchange_time_ns(message: dict[str, Any]) -> int | None:
    value = message.get("time")
    if not value:
        return None
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1_000_000_000)
    except (ValueError, TypeError):
        return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class OrderBook:
    def __init__(self) -> None:
        self.bids: dict[str, str] = {}
        self.asks: dict[str, str] = {}
        self.ready = False

    def snapshot(self, message: dict[str, Any]) -> None:
        self.bids = {str(price): str(size) for price, size in message["bids"] if float(size) > 0}
        self.asks = {str(price): str(size) for price, size in message["asks"] if float(size) > 0}
        self.ready = True

    def update(self, changes: list[list[str]]) -> None:
        for side, price, size in changes:
            levels = self.bids if side == "buy" else self.asks
            if float(size) == 0:
                levels.pop(str(price), None)
            else:
                levels[str(price)] = str(size)

    def top(self, depth: int = 10) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
        bids = tuple(heapq.nlargest(depth, self.bids.items(), key=lambda row: float(row[0])))
        asks = tuple(heapq.nsmallest(depth, self.asks.items(), key=lambda row: float(row[0])))
        return bids, asks

    def is_valid(self, depth: int = 10) -> bool:
        bids, asks = self.top(depth)
        return bool(bids and asks and float(bids[0][0]) < float(asks[0][0]))


class Capture:
    def __init__(self, config: dict[str, Any], output: Path) -> None:
        self.market = config["market"]
        self.product = self.market["product"]
        self.interval_ns = self.market["snapshot_interval_ms"] * 1_000_000
        self.depth = self.market["depth"]
        self.partition_ns = self.market["partition_minutes"] * 60 * 1_000_000_000
        self.output = output
        self.stopping = asyncio.Event()
        self.session_id = ""
        self.segment_id = ""
        self.book = OrderBook()
        self.raw_rows: list[dict[str, Any]] = []
        self.book_rows: list[dict[str, Any]] = []
        self.trade_rows: list[dict[str, Any]] = []
        self.next_snapshot_ns = 0
        self.partition_start_ns = 0
        self.last_trade_id: int | None = None
        self.gaps: list[dict[str, Any]] = []
        self.sequence_gaps: list[dict[str, Any]] = []
        self.capture_started_ns = 0

    def stop(self) -> None:
        self.stopping.set()

    async def run(self, duration_seconds: float | None = None) -> None:
        loop = asyncio.get_running_loop()
        self.capture_started_ns = time.time_ns()
        self.record_manifest({
            "kind": "capture_start",
            "time_ns": self.capture_started_ns,
            "product": self.product,
            "snapshot_interval_ms": self.market["snapshot_interval_ms"],
            "depth": self.depth,
        })
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop)
            except NotImplementedError:
                pass
        if duration_seconds is not None:
            loop.call_later(duration_seconds, self.stop)

        backoff_seconds = 1.0
        while not self.stopping.is_set():
            self.session_id = uuid.uuid4().hex[:12]
            self.segment_id = uuid.uuid4().hex[:12]
            self.book = OrderBook()
            self.last_trade_id = None
            self._last_sequence = None
            self.next_snapshot_ns = 0
            LOG.info("connecting to %s", self.market["endpoint"])
            try:
                async with connect(
                    self.market["endpoint"],
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                    max_queue=4096,
                ) as websocket:
                    await websocket.send(json.dumps({
                        "type": "subscribe",
                        "product_ids": [self.product],
                        "channels": ["level2_batch", "matches", "heartbeat"],
                    }))
                    LOG.info("subscribed to BTC-USD level2_batch, matches, heartbeat")
                    backoff_seconds = 1.0
                    while not self.stopping.is_set():
                        try:
                            payload = await asyncio.wait_for(
                                websocket.recv(),
                                timeout=self.market["heartbeat_timeout_seconds"] + 2,
                            )
                        except asyncio.TimeoutError:
                            raise ConnectionError("no feed message received before timeout")
                        received_ns = time.time_ns()
                        await self.handle(str(payload), received_ns)
                        if received_ns - self.partition_start_ns >= self.partition_ns:
                            self.flush()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self.stopping.is_set():
                    break
                closed_ns = time.time_ns()
                self.gaps.append({
                    "closed_ns": closed_ns,
                    "session_id": self.session_id,
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                self.record_manifest({"kind": "disconnect", **self.gaps[-1]})
                LOG.warning("feed interrupted (%s); reconnecting in %.0f s", exc, backoff_seconds)
                self.flush()
                try:
                    await asyncio.wait_for(self.stopping.wait(), timeout=backoff_seconds)
                except asyncio.TimeoutError:
                    pass
                backoff_seconds = min(backoff_seconds * 2, 30)
        self.flush()
        self.record_manifest({
            "kind": "capture_end",
            "time_ns": time.time_ns(),
            "started_ns": self.capture_started_ns,
            "product": self.product,
        })

    async def handle(self, payload: str, received_ns: int) -> None:
        message = json.loads(payload)
        msg_type = message.get("type", "")
        if self.book.ready:
            self._sample_until(received_ns, inclusive=False)
        self.raw_rows.append(asdict(RawEvent(
            product=self.product,
            session_id=self.session_id,
            received_ns=received_ns,
            exchange_ns=exchange_time_ns(message),
            payload=payload,
        )))
        if msg_type == "snapshot" and message.get("product_id") == self.product:
            self.book.snapshot(message)
            self.segment_id = uuid.uuid4().hex[:12]
            self.next_snapshot_ns = received_ns
        elif msg_type == "l2update" and message.get("product_id") == self.product:
            if self.book.ready:
                self.book.update(message.get("changes", []))
                sequence = message.get("sequence")
                if sequence is not None:
                    if getattr(self, "_last_sequence", None) is not None and sequence != self._last_sequence + 1:
                        self.sequence_gaps.append({"time_ns": received_ns, "expected": self._last_sequence + 1, "actual": sequence})
                        self.record_manifest({"kind": "sequence_gap", **self.sequence_gaps[-1]})
                        self.segment_id = uuid.uuid4().hex[:12]
                    self._last_sequence = sequence
        elif msg_type in {"match", "last_match"} and message.get("product_id") == self.product:
            trade_id = message.get("trade_id")
            if trade_id is not None:
                trade_id = int(trade_id)
                is_new_trade = self.last_trade_id is None or trade_id > self.last_trade_id
                if is_new_trade and self.last_trade_id is not None and trade_id != self.last_trade_id + 1:
                    self.sequence_gaps.append({"time_ns": received_ns, "expected_trade_id": self.last_trade_id + 1, "actual_trade_id": trade_id})
                    self.record_manifest({"kind": "trade_gap", **self.sequence_gaps[-1]})
                    self.segment_id = uuid.uuid4().hex[:12]
                if is_new_trade:
                    self.last_trade_id = trade_id
                if is_new_trade and msg_type == "match" and message.get("side") in {"buy", "sell"} and exchange_time_ns(message) is not None:
                    self.trade_rows.append(asdict(Trade(
                        product=self.product,
                        session_id=self.session_id,
                        segment_id=self.segment_id,
                        trade_id=trade_id,
                        received_ns=received_ns,
                        exchange_ns=exchange_time_ns(message) or received_ns,
                        price=str(message["price"]),
                        size=str(message["size"]),
                        aggressor_side="buy" if message["side"] == "sell" else "sell",
                    )))
        elif msg_type == "heartbeat" and message.get("product_id") == self.product:
            latest_trade_id = message.get("last_trade_id")
            if latest_trade_id is not None:
                latest_trade_id = int(latest_trade_id)
                if self.last_trade_id is not None and latest_trade_id > self.last_trade_id:
                    self.sequence_gaps.append({
                        "time_ns": received_ns,
                        "expected_trade_id": self.last_trade_id + 1,
                        "actual_trade_id": latest_trade_id,
                    })
                    self.record_manifest({"kind": "trade_gap", **self.sequence_gaps[-1]})
                    self.segment_id = uuid.uuid4().hex[:12]
                self.last_trade_id = max(self.last_trade_id or latest_trade_id, latest_trade_id)
        if self.book.ready:
            self._sample_until(received_ns)

    def _sample_until(self, received_ns: int, inclusive: bool = True) -> None:
        if not self.next_snapshot_ns:
            self.next_snapshot_ns = received_ns
        while self.next_snapshot_ns < received_ns or (inclusive and self.next_snapshot_ns == received_ns):
            bids, asks = self.book.top(self.depth)
            if self.book.is_valid(self.depth):
                self.book_rows.append(asdict(BookSnapshot(
                    product=self.product,
                    session_id=self.session_id,
                    segment_id=self.segment_id,
                    time_ns=self.next_snapshot_ns,
                    bids=bids,
                    asks=asks,
                )))
            self.next_snapshot_ns += self.interval_ns

    def flush(self) -> None:
        if not self.raw_rows and not self.book_rows and not self.trade_rows:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        timestamp_ns = time.time_ns()
        stamp = datetime.fromtimestamp(timestamp_ns / 1e9, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for name, attribute in (("raw", "raw_rows"), ("books", "book_rows"), ("trades", "trade_rows")):
            rows = getattr(self, attribute)
            if not rows:
                continue
            directory = self.output / name
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{stamp}-{uuid.uuid4().hex[:6]}.parquet"
            temporary_path = path.with_suffix(".parquet.tmp")
            pq.write_table(pa.Table.from_pylist(rows), temporary_path, compression="zstd")
            temporary_path.replace(path)
            self.record_manifest({
                "kind": "partition",
                "table": name,
                "path": str(path.relative_to(self.output)),
                "rows": len(rows),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            })
            setattr(self, attribute, [])
        self.partition_start_ns = timestamp_ns

    def record_manifest(self, entry: dict[str, Any]) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / "capture-manifest.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")


async def run_capture(config: dict[str, Any], output: Path, duration_seconds: float | None) -> None:
    capture = Capture(config, output)
    await capture.run(duration_seconds)
