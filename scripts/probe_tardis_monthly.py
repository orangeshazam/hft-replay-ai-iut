"""List all first-of-month files advertised by Tardis Coinbase export metadata."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
from urllib.request import urlopen


METADATA_URL = "https://api.tardis.dev/v1/exchanges/coinbase"
BASE_URL = "https://datasets.tardis.dev/v1/coinbase"
DATA_TYPES = ("book_snapshot_25", "trades")


def _next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


def first_of_month_dates(start: date, end_exclusive: date) -> list[date]:
    day = start if start.day == 1 else _next_month(start)
    days = []
    while day < end_exclusive:
        days.append(day)
        day = _next_month(day)
    return days


def build_inventory(metadata: dict, start_month: str | None, end_month: str | None) -> dict:
    exported = metadata["datasets"]
    instrument = next(item for item in exported["symbols"] if item["id"] == "BTC-USD")
    if not set(DATA_TYPES).issubset(instrument["dataTypes"]):
        raise ValueError("Tardis no longer advertises both required CSV datasets for Coinbase BTC-USD")
    first = max(date.fromisoformat(item[:10]) for item in (exported["exportedFrom"], instrument["availableSince"]))
    until = min(date.fromisoformat(item[:10]) for item in (exported["exportedUntil"], instrument["availableTo"]))
    requested_start, requested_end = first, until
    if start_month:
        requested_start = max(first, date.fromisoformat(start_month + "-01"))
    if end_month:
        requested_end = min(until, _next_month(date.fromisoformat(end_month + "-01")))
    days = []
    for day in first_of_month_dates(requested_start, requested_end):
        path_date = day.strftime("%Y/%m/%d")
        days.append({
            "date": day.isoformat(),
            "files": {
                kind: {"url": f"{BASE_URL}/{kind}/{path_date}/BTC-USD.csv.gz"}
                for kind in DATA_TYPES
            },
        })
    if not days:
        raise ValueError("No first-of-month dates fall in the requested export range")
    return {
        "source": "Tardis.dev public monthly CSV datasets · Coinbase Exchange · BTC-USD",
        "metadata_url": METADATA_URL,
        "listed_at": datetime.now(timezone.utc).isoformat(),
        "export_start": first.isoformat(),
        "export_end_exclusive": until.isoformat(),
        "export_bounds_from_provider": True,
        "days": days,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-month", help="Optional YYYY-MM lower bound")
    parser.add_argument("--end-month", help="Optional YYYY-MM upper bound")
    parser.add_argument("--metadata", type=Path, help="Use a saved response from the Coinbase metadata API")
    parser.add_argument("--output", type=Path, default=Path("data/tardis-monthly-availability.json"))
    args = parser.parse_args()
    if args.metadata:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    else:
        with urlopen(METADATA_URL, timeout=25) as response:
            metadata = json.load(response)
    inventory = build_inventory(metadata, args.start_month, args.end_month)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    dates = inventory["days"]
    print(f"Listed {len(dates)} metadata candidates, {dates[0]['date']} to {dates[-1]['date']}. "
          "Each file is confirmed during acquisition.")


if __name__ == "__main__":
    main()
