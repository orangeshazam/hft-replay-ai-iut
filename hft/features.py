"""Causal order-book and trade features and forward direction labels."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any

FEATURE_NAMES = (
    "return_1s_bps", "return_3s_bps", "return_5s_bps",
    "volatility_1s_bps", "volatility_3s_bps", "volatility_5s_bps",
    "spread_bps", "imbalance_top1", "imbalance_top10", "depth_ratio_top10",
    "trade_imbalance_1s", "trade_imbalance_3s", "trade_imbalance_5s",
    "trade_count_1s", "trade_count_3s", "trade_count_5s",
)
HORIZONS = (1, 3, 5)


@dataclass(frozen=True, slots=True)
class FeatureRow:
    time_ns: int
    segment_id: str
    mid: float
    values: tuple[float, ...]


def _levels(snapshot: dict[str, Any], side: str) -> list[tuple[float, float]]:
    return [(float(price), float(size)) for price, size in snapshot[side]]


def build_features(
    snapshots: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    interval_ms: int = 250,
) -> list[FeatureRow]:
    """Build features using only trades received by each snapshot cutoff."""
    snapshots = sorted(snapshots, key=lambda row: row["time_ns"])
    unique_trades: dict[tuple[str, int], dict[str, Any]] = {}
    for trade in trades:
        unique_trades.setdefault((trade["product"], int(trade["trade_id"])), trade)
    trades = sorted(unique_trades.values(), key=lambda row: row["received_ns"])
    trades_by_segment: dict[str, tuple[list[int], list[float], list[float]]] = {}
    grouped_trades: dict[str, list[dict[str, Any]]] = {}
    for trade in trades:
        grouped_trades.setdefault(trade["segment_id"], []).append(trade)
    for segment, segment_trades in grouped_trades.items():
        times = [trade["received_ns"] for trade in segment_trades]
        signed_prefix = [0.0]
        count_prefix = [0.0]
        for trade in segment_trades:
            if "signed_size" in trade:
                signed_delta = float(trade["signed_size"])
            else:
                direction = 1 if trade["aggressor_side"] == "buy" else -1
                signed_delta = direction * float(trade["size"])
            trade_count = float(trade.get("trade_count", 1))
            signed_prefix.append(signed_prefix[-1] + signed_delta)
            count_prefix.append(count_prefix[-1] + trade_count)
        trades_by_segment[segment] = (times, signed_prefix, [float(value) for value in count_prefix])

    interval_ns = interval_ms * 1_000_000
    rows: list[FeatureRow] = []
    mids: list[float] = []
    segment_start = 0
    for index, snapshot in enumerate(snapshots):
        bids = _levels(snapshot, "bids")
        asks = _levels(snapshot, "asks")
        if not bids or not asks or bids[0][0] >= asks[0][0]:
            segment_start = len(mids)
            continue
        if (
            index == 0
            or snapshot["segment_id"] != snapshots[index - 1]["segment_id"]
            or snapshot["time_ns"] - snapshots[index - 1]["time_ns"] != interval_ns
        ):
            segment_start = len(mids)
        mid = (bids[0][0] + asks[0][0]) / 2
        mids.append(mid)
        position = len(mids) - 1
        def lag_return(seconds: int) -> float:
            lag = seconds * 1_000_000_000 // interval_ns
            if position < lag or position - lag < segment_start:
                return 0.0
            return 10_000 * math.log(mid / mids[position - lag])

        returns = [lag_return(h) for h in HORIZONS]
        volatilities: list[float] = []
        for seconds in HORIZONS:
            count = seconds * 1_000_000_000 // interval_ns
            start = max(segment_start, position - count + 1)
            changes = [
                10_000 * math.log(mids[i] / mids[i - 1])
                for i in range(max(start, segment_start + 1), position + 1)
            ]
            volatilities.append(math.sqrt(sum(change * change for change in changes) / len(changes)) if changes else 0.0)

        bid_depth_1 = bids[0][1]
        ask_depth_1 = asks[0][1]
        bid_depth = sum(size for _, size in bids)
        ask_depth = sum(size for _, size in asks)
        imbalance_1 = (bid_depth_1 - ask_depth_1) / max(bid_depth_1 + ask_depth_1, 1e-12)
        imbalance_10 = (bid_depth - ask_depth) / max(bid_depth + ask_depth, 1e-12)
        spread_bps = 10_000 * (asks[0][0] - bids[0][0]) / mid

        trade_times, signed_prefix, count_prefix = trades_by_segment.get(
            snapshot["segment_id"], ([], [0.0], [0.0])
        )
        trade_end = bisect.bisect_right(trade_times, snapshot["time_ns"])
        trade_values: list[float] = []
        trade_counts: list[float] = []
        for seconds in HORIZONS:
            start_ns = snapshot["time_ns"] - seconds * 1_000_000_000
            trade_start = bisect.bisect_right(trade_times, start_ns, 0, trade_end)
            trade_values.append(signed_prefix[trade_end] - signed_prefix[trade_start])
            trade_counts.append(count_prefix[trade_end] - count_prefix[trade_start])
        values = tuple(
            returns + volatilities + [
                spread_bps, imbalance_1, imbalance_10, bid_depth / max(ask_depth, 1e-12),
            ] + trade_values + trade_counts
        )
        rows.append(FeatureRow(
            time_ns=snapshot["time_ns"],
            segment_id=snapshot["segment_id"],
            mid=mid,
            values=values,
        ))
    return rows


def direction_label(current_mid: float, future_mid: float, threshold_bps: float) -> int:
    """Return down=0, flat=1, up=2."""
    change_bps = 10_000 * math.log(future_mid / current_mid)
    if change_bps > threshold_bps:
        return 2
    if change_bps < -threshold_bps:
        return 0
    return 1


def build_labels(
    rows: list[FeatureRow],
    interval_ms: int = 250,
    threshold_bps: float = 0.1,
) -> dict[int, list[int | None]]:
    labels: dict[int, list[int | None]] = {}
    for horizon in HORIZONS:
        steps = horizon * 1000 // interval_ms
        target: list[int | None] = [None] * len(rows)
        for index, row in enumerate(rows[:-steps]):
            future = rows[index + steps]
            if row.segment_id == future.segment_id and future.time_ns - row.time_ns == steps * interval_ms * 1_000_000:
                target[index] = direction_label(row.mid, future.mid, threshold_bps)
        labels[horizon] = target
    return labels
