"""Vectorized causal features for Coinbase best quotes, depth, and signed trade flow."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


@dataclass(frozen=True)
class MarketFeatures:
    time_ns: np.ndarray
    mid: np.ndarray
    segment_start: np.ndarray
    values: np.ndarray
    names: tuple[str, ...]


def _depth(column) -> tuple[np.ndarray, np.ndarray]:
    flat = pc.list_flatten(pc.list_flatten(column))
    pairs = pc.cast(flat, pa.float64()).to_numpy().reshape(len(column), 10, 2)
    return pairs[:, :, 0], pairs[:, :, 1]


def _prefix(values):
    return np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))


def read_features(book_path: Path, trades_path: Path, interval_ms: int) -> MarketFeatures:
    book = pq.read_table(book_path, columns=["time_ns", "segment_id", "bids", "asks"])
    trades = pq.read_table(trades_path, columns=["received_ns", "trade_id", "size", "price", "aggressor_side"])
    times = book["time_ns"].to_numpy()
    bid, bid_size = _depth(book["bids"])
    ask, ask_size = _depth(book["asks"])
    if np.any(bid[:, 0] >= ask[:, 0]):
        raise ValueError("Invalid crossed book")
    keep = np.sort(np.unique(trades["trade_id"].to_numpy(), return_index=True)[1])
    return compute_features(
        times, np.asarray(book["segment_id"].to_pylist()), bid, bid_size, ask, ask_size,
        trades["received_ns"].to_numpy()[keep],
        pc.cast(trades["size"], pa.float64()).to_numpy()[keep],
        pc.cast(trades["price"], pa.float64()).to_numpy()[keep],
        np.asarray(trades["aggressor_side"].to_pylist())[keep] == "buy", interval_ms,
    )


def compute_features(times, segments, bid, bid_size, ask, ask_size, trade_times,
                     trade_size, trade_price, buyer, interval_ms: int) -> MarketFeatures:
    """At each cutoff, read only the current book and preceding quotes and trades."""
    n = len(times)
    if not n or np.any(np.diff(times) <= 0):
        raise ValueError("Book cutoffs must be nonempty and ordered")
    unit = interval_ms * 1_000_000
    index = np.arange(n)
    breaks = np.r_[True, (np.diff(times) != unit) | (segments[1:] != segments[:-1])]
    start = np.maximum.accumulate(np.where(breaks, index, 0))

    mid = (bid[:, 0] + ask[:, 0]) * 0.5
    logmid = np.log(mid)
    spread = (ask[:, 0] - bid[:, 0]) / mid * 10_000
    bid_gap = (mid[:, None] - bid) / mid[:, None] * 10_000
    ask_gap = (ask - mid[:, None]) / mid[:, None] * 10_000
    features = {"spread_bps": spread}
    for level in (0, 1, 2, 4, 9):
        a, b = ask_size[:, level], bid_size[:, level]
        features[f"ask_depth_{level}"] = np.log1p(a)
        features[f"bid_depth_{level}"] = np.log1p(b)
        features[f"ask_distance_{level}"] = ask_gap[:, level]
        features[f"bid_distance_{level}"] = bid_gap[:, level]
    for depth in (1, 2, 5, 10):
        a = ask_size[:, :depth].sum(axis=1)
        b = bid_size[:, :depth].sum(axis=1)
        features[f"imbalance_{depth}"] = (b - a) / np.maximum(b + a, 1e-12)
        features[f"depth_{depth}"] = np.log1p(b + a)
    for width in (0.05, 0.1, 0.25, 0.5, 1.0):
        a = (ask_size * (ask_gap <= width)).sum(axis=1)
        b = (bid_size * (bid_gap <= width)).sum(axis=1)
        features[f"band_depth_{width}"] = np.log1p(b + a)
        features[f"band_imbalance_{width}"] = (b - a) / np.maximum(b + a, 1e-12)

    imbalance = features["imbalance_1"]
    features["microprice_offset"] = spread * imbalance / 2
    features["next_quote_gap_skew"] = (ask_gap[:, 1] - ask_gap[:, 0]) - (bid_gap[:, 1] - bid_gap[:, 0])
    prev = np.maximum(start, index - 1)
    returns = (logmid - logmid[prev]) * 10_000
    bid_now, bid_old = bid[:, 0], bid[prev, 0]
    ask_now, ask_old = ask[:, 0], ask[prev, 0]
    qb, qa = bid_size[:, 0], ask_size[:, 0]
    ofi = (qb * (bid_now >= bid_old) - qb[prev] * (bid_now <= bid_old)
           - qa * (ask_now <= ask_old) + qa[prev] * (ask_now >= ask_old))
    sq = _prefix(np.square(returns))
    signed_flow = _prefix(ofi)
    quote_moves = _prefix((bid_now != bid_old) | (ask_now != ask_old))
    for side, price in (("bid", bid_now), ("ask", ask_now)):
        changes = breaks | (price != price[prev])
        features[f"{side}_age_s"] = (times - times[np.maximum.accumulate(np.where(changes, index, 0))]) / 1e9

    trade_order = np.argsort(trade_times, kind="stable")
    trade_times, trade_size, trade_price, buyer = (
        column[trade_order] for column in (trade_times, trade_size, trade_price, buyer)
    )
    buy_vol = _prefix(trade_size * buyer)
    sell_vol = _prefix(trade_size * ~buyer)
    traded_value = _prefix(trade_size * trade_price)
    tape_end = np.searchsorted(trade_times, times, side="right")
    for ms in (250, 500, 1000, 2000, 3000, 5000, 10000, 30000, 60000):
        lag = max(1, ms // interval_ms)
        back = np.maximum(start, index - lag)
        features[f"return_{ms}"] = (logmid - logmid[back]) * 10_000
        features[f"volatility_{ms}"] = np.sqrt(np.maximum(sq[index+1] - sq[back+1], 0) / np.maximum(index - back, 1))
        features[f"ofi_{ms}"] = np.arcsinh(signed_flow[index+1] - signed_flow[back+1])
        features[f"quote_moves_{ms}"] = quote_moves[index+1] - quote_moves[back+1]
        features[f"spread_change_{ms}"] = spread - spread[back]
        features[f"imbalance_change_{ms}"] = imbalance - imbalance[back]
        tape_start = np.maximum(
            np.searchsorted(trade_times, times - ms * 1_000_000, side="right"),
            np.searchsorted(trade_times, times[start], side="left"),
        )
        bv, sv = buy_vol[tape_end] - buy_vol[tape_start], sell_vol[tape_end] - sell_vol[tape_start]
        volume = bv + sv
        features[f"trade_imbalance_{ms}"] = (bv - sv) / np.maximum(volume, 1e-12)
        features[f"trade_volume_{ms}"] = np.log1p(volume)
        features[f"trade_count_{ms}"] = tape_end - tape_start
        value = traded_value[tape_end] - traded_value[tape_start]
        features[f"trade_vwap_distance_{ms}"] = np.where(volume > 1e-10, (value / np.maximum(volume, 1e-10) / mid - 1) * 10_000, 0)
    return MarketFeatures(times, mid, start, np.column_stack(tuple(features.values())).astype(np.float32), tuple(features))


def direction_examples(features: MarketFeatures, horizon: int, interval_ms: int,
                       threshold_bps: float, stride: int, offset: int = 0):
    steps = horizon * 1000 // interval_ms
    candidates = np.arange(len(features.mid) - steps)
    first = features.segment_start[candidates]
    eligible = candidates[(candidates - first >= 5000 // interval_ms)
                          & (features.segment_start[candidates + steps] == first)]
    rows = eligible[offset::stride]
    moves = 10_000 * np.log(features.mid[rows + steps] / features.mid[rows])
    labels = np.where(moves > threshold_bps, 2, np.where(moves < -threshold_bps, 0, 1))
    return rows, moves, labels
