"""Delayed, spread-aware paper trading for replayed prediction signals."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Iterable
from typing import Any


@dataclass(frozen=True, slots=True)
class TradingCosts:
    fee_rate: float = 0.001
    slippage_bps: float = 1.0
    delay_ms: int = 250
    starting_cash: float = 10_000.0
    order_notional: float = 1_000.0


def simulate(
    snapshots: list[dict[str, Any]],
    probabilities: list[list[float]],
    horizon_seconds: int,
    confidence_threshold: float,
    costs: TradingCosts = TradingCosts(),
    interval_ms: int = 250,
) -> dict[str, Any]:
    """Replay one-long-position signals and return an auditable fill ledger."""
    if len(snapshots) != len(probabilities):
        raise ValueError("one probability vector is required for each snapshot")
    ordered = sorted(zip(snapshots, probabilities), key=lambda row: row[0]["time_ns"])
    return simulate_ordered(ordered, len(ordered), horizon_seconds, confidence_threshold, costs, interval_ms)


def simulate_ordered(
    ordered: Iterable[tuple[dict[str, Any], list[float]]],
    expected_rows: int,
    horizon_seconds: int,
    confidence_threshold: float,
    costs: TradingCosts,
    interval_ms: int,
    close_at_utc_day_end: bool = False,
) -> dict[str, Any]:
    """Replay chronologically ordered quotes while keeping a compact equity preview."""
    if horizon_seconds <= 0 or costs.delay_ms < 0 or costs.fee_rate < 0 or costs.slippage_bps < 0:
        raise ValueError("horizon and trading cost inputs are invalid")
    if costs.order_notional <= 0 or costs.starting_cash <= 0:
        raise ValueError("starting cash and order notional must be positive")
    cash = costs.starting_cash
    position: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    ledger: list[dict[str, Any]] = []
    equity_preview: list[dict[str, float | int]] = []
    curve_stride = max(1, (expected_rows + 1199) // 1200)
    row_count = 0
    marked_equity = peak = costs.starting_cash
    max_drawdown = 0.0
    delay_ns = costs.delay_ms * 1_000_000
    horizon_ns = horizon_seconds * 1_000_000_000
    day_ns = 86_400_000_000_000
    interval_ns = interval_ms * 1_000_000
    scheduled_exit_ns = ((horizon_ns + delay_ns + interval_ns - 1) // interval_ns) * interval_ns
    slippage = costs.slippage_bps / 10_000
    previous: dict[str, Any] | None = None

    def book(snapshot: dict[str, Any]) -> tuple[float, float, float]:
        bid = float(snapshot["bids"][0][0])
        ask = float(snapshot["asks"][0][0])
        ask_size = float(snapshot["asks"][0][1])
        return bid, ask, ask_size

    def exit_position(timestamp: int, bid: float, reason: str) -> None:
        nonlocal position, cash
        fill_price = bid * (1 - slippage)
        gross = (fill_price - position["entry_price"]) * position["quantity"]
        fee = fill_price * position["quantity"] * costs.fee_rate
        cash += fill_price * position["quantity"] - fee
        ledger.append({
            "event": "exit", "time_ns": timestamp, "price": fill_price,
            "quantity": position["quantity"], "gross_pnl": gross, "fee": fee,
            "net_trade_pnl": gross - fee - position["entry_fee"], "reason": reason,
        })
        position = None

    for snapshot, probs in ordered:
        timestamp = snapshot["time_ns"]
        bid, ask, ask_size = book(snapshot)
        new_day = previous is not None and timestamp // day_ns != previous["time_ns"] // day_ns
        gap = previous is not None and (
            snapshot["segment_id"] != previous["segment_id"]
            or timestamp - previous["time_ns"] > interval_ns
            or (close_at_utc_day_end and new_day)
        )
        if gap and pending is not None:
            ledger.append({"event": "cancel", "time_ns": timestamp, "reason": "data_gap"})
            pending = None
        if position is not None and (gap or timestamp >= position["exit_eligible_ns"]):
            if close_at_utc_day_end and new_day:
                previous_bid, _, _ = book(previous)
                exit_position(previous["time_ns"], previous_bid, "session_end_close_estimate")
            else:
                exit_position(timestamp, bid, "data_gap" if gap else "horizon")
        if pending is not None and position is None and timestamp >= pending["eligible_ns"]:
            fill_price = ask * (1 + slippage)
            quantity = min(costs.order_notional / fill_price, ask_size)
            notional = quantity * fill_price
            fee = notional * costs.fee_rate
            if quantity > 0 and notional + fee <= cash:
                cash -= notional + fee
                position = {
                    "entry_price": fill_price,
                    "quantity": quantity,
                    "entry_fee": fee,
                    "exit_eligible_ns": pending["exit_due_ns"] + delay_ns,
                }
                ledger.append({
                    "event": "entry",
                    "time_ns": timestamp,
                    "price": fill_price,
                    "quantity": quantity,
                    "fee": fee,
                })
            else:
                ledger.append({"event": "cancel", "time_ns": timestamp, "reason": "insufficient_cash_or_liquidity"})
            pending = None
        if position is None and pending is None and not gap:
            up_probability = float(probs[2])
            exits_before_midnight = (timestamp + scheduled_exit_ns) // day_ns == timestamp // day_ns
            if up_probability >= confidence_threshold and (not close_at_utc_day_end or exits_before_midnight):
                pending = {
                    "eligible_ns": timestamp + delay_ns,
                    "exit_due_ns": timestamp + horizon_ns,
                }
        marked_equity = cash + (position["quantity"] * bid if position else 0.0)
        peak = max(peak, marked_equity)
        max_drawdown = max(max_drawdown, (peak - marked_equity) / peak)
        if row_count % curve_stride == 0:
            equity_preview.append({"time_ns": timestamp, "equity": marked_equity})
        row_count += 1
        previous = snapshot

    if position is not None and close_at_utc_day_end:
        bid, _, _ = book(previous)
        exit_position(previous["time_ns"], bid, "session_end_close_estimate")
        marked_equity = cash
        max_drawdown = max(max_drawdown, (peak - marked_equity) / peak)
    if position is not None:
        bid, _, _ = book(previous)
        exposure = position["quantity"] * bid
    else:
        exposure = 0.0
    entry_fees = sum(row["fee"] for row in ledger if row["event"] == "entry")
    exit_fees = sum(row["fee"] for row in ledger if row["event"] == "exit")
    if previous is not None and equity_preview[-1]["time_ns"] != previous["time_ns"]:
        equity_preview.append({"time_ns": previous["time_ns"], "equity": marked_equity})
    elif equity_preview:
        equity_preview[-1]["equity"] = marked_equity
    return {
        "costs": {**asdict(costs), **({"close_at_utc_day_end": True} if close_at_utc_day_end else {})},
        "ledger": ledger,
        "equity_curve": equity_preview,
        "equity_curve_samples": row_count,
        "trade_count": sum(row["event"] == "exit" for row in ledger),
        "net_pnl": marked_equity - costs.starting_cash,
        "max_drawdown": max_drawdown,
        "fees_paid": entry_fees + exit_fees,
        "open_exposure": exposure,
    }
