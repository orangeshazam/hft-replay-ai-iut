"""Shared capture records. All timestamps are Unix UTC nanoseconds."""

from dataclasses import dataclass
from typing import Literal

Level = tuple[str, str]
Side = Literal["buy", "sell"]


@dataclass(frozen=True, slots=True)
class RawEvent:
    product: str
    session_id: str
    received_ns: int
    exchange_ns: int | None
    payload: str


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    product: str
    session_id: str
    segment_id: str
    time_ns: int
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]


@dataclass(frozen=True, slots=True)
class Trade:
    product: str
    session_id: str
    segment_id: str
    trade_id: int
    received_ns: int
    exchange_ns: int
    price: str
    size: str
    aggressor_side: Side
