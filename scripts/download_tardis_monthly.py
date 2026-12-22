"""Resume acquisition of all public monthly Coinbase BTC-USD Parquet partitions."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from import_tardis import import_window
from probe_tardis_monthly import BASE_URL, DATA_TYPES, first_of_month_dates


DAY_NS = 86_400_000_000_000
INTERVAL_MS = 500


class TransferDeferred(RuntimeError):
    def __init__(self, delay: str | None):
        now = datetime.now(timezone.utc)
        if delay and delay.isdecimal():
            self.retry_at = now + timedelta(seconds=int(delay))
        elif delay:
            self.retry_at = parsedate_to_datetime(delay).astimezone(timezone.utc)
        else:
            self.retry_at = now + timedelta(minutes=1)
        super().__init__(f"Tardis returned HTTP 429. Retry after {self.retry_at.isoformat()}.")


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _download(url: str, target: Path) -> bool:
    """Download one complete archive. Return False for a confirmed missing file."""
    if target.is_file():
        return True
    part = target.with_suffix(target.suffix + ".part")
    key = os.environ.get("TARDIS_API_KEY")
    if key and not re.fullmatch(r"[A-Za-z0-9_.~+/=-]+", key):
        raise ValueError("Invalid TARDIS_API_KEY format")
    config = f'header = "Authorization: Bearer {key}"\n' if key else ""
    with TemporaryDirectory() as directory:
        headers_file = Path(directory) / "headers"
        command = [
            "curl", "--config", "-", "--silent", "--show-error", "--fail", "--location",
            "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "20",
            "--speed-limit", "1024", "--speed-time", "90", "--continue-at", "-",
            "--dump-header", str(headers_file), "--output", str(part), url,
        ]
        result = subprocess.run(command, input=config, capture_output=True, text=True)
        headers_text = headers_file.read_text(encoding="iso-8859-1") if headers_file.exists() else ""
    responses = []
    for block in headers_text.split("\n\n"):
        lines = block.splitlines()
        if not lines or not lines[0].startswith("HTTP/") or lines[0].lower().endswith("connection established"):
            continue
        headers = {}
        for line in lines[1:]:
            name, separator, value = line.partition(":")
            if separator:
                headers[name.lower()] = value.strip()
        responses.append((int(lines[0].split()[1]), headers))
    status, headers = responses[-1] if responses else (0, {})
    if status == 429:
        raise TransferDeferred(headers.get("retry-after"))
    if len(responses) == 1 and status in (404, 410):
        part.unlink(missing_ok=True)
        return False
    size = next((fields["x-dataset-size"] for _, fields in responses if "x-dataset-size" in fields), None)
    if size is None and status == 206:
        size = headers.get("content-range", "").rsplit("/", 1)[-1]
    if size is None and status == 200:
        size = headers.get("content-length")
    actual = part.stat().st_size if part.is_file() else 0
    complete = size and size.isdecimal() and actual == int(size)
    if result.returncode and not (status == 416 and complete):
        raise RuntimeError(f"Tardis download interrupted (HTTP {status}, curl {result.returncode}): {url}")
    if size and size.isdecimal() and not complete:
        raise RuntimeError(f"Incomplete Tardis file: {actual:,} of {int(size):,} bytes: {url}")
    if not actual:
        raise RuntimeError(f"Tardis returned a zero-byte transport response: {url}")
    part.replace(target)
    return True


def _verified_archive(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with gzip.open(path, "rb") as stream:
        header = stream.readline()
        has_rows = bool(header and stream.readline())
        while stream.read(4 * 1024 * 1024):
            pass
    return {"bytes": path.stat().st_size, "sha256": digest, "has_rows": has_rows}


def _save_state(output: Path, inventory: dict, state: dict) -> dict:
    dates = _catalog_dates(inventory)
    days = []
    for day in dates:
        item = state["dates"].get(day, {"date": day, "status": "pending"})
        if item["status"] == "imported" and not _has_partitions(output, day):
            item = {"date": day, "status": "pending"}
        days.append(item)
    sessions = [item for item in days if item["status"] == "imported"]
    missing = [item["date"] for item in days if item["status"] == "missing"]
    pending = [item["date"] for item in days if item["status"] == "pending"]
    manifest = {
        "source": "Tardis.dev · Coinbase Exchange", "synthetic": False,
        "market": "BTC-USD", "display_market": "BTC-USD · Coinbase spot",
        "snapshot_interval_ms": INTERVAL_MS, "max_book_age_ms": 2000, "book_depth": 10,
        "metadata_url": inventory["metadata_url"], "inventory_listed_at": inventory["listed_at"],
        "export_start": inventory["export_start"], "export_end_exclusive": inventory["export_end_exclusive"],
        "export_bounds_from_provider": inventory.get("export_bounds_from_provider") is True,
        "candidate_dates": len(days), "pending_dates": pending, "missing_dates": missing,
        "inventory_complete": inventory.get("export_bounds_from_provider") is True and not pending,
        "sample_days": [item["date"] for item in sessions],
        "snapshot_rows": sum(item["snapshot_rows"] for item in sessions),
        "trade_rows": sum(item["trade_rows"] for item in sessions),
        "segments": sum(item["segments"] for item in sessions),
        "start_ns": sessions[0]["start_ns"] if sessions else None,
        "end_ns": sessions[-1]["end_ns"] if sessions else None,
        "sessions": sessions,
        "coverage_note": "Separate first-of-month UTC sessions from Coinbase BTC-USD. Other days are outside this archive sample.",
    }
    manifest["dataset_id"] = hashlib.sha256(json.dumps({
        "interval_ms": INTERVAL_MS,
        "days": [(item["date"], item["files"], item["snapshot_rows"], item["trade_rows"]) for item in sessions],
    }, sort_keys=True).encode()).hexdigest()
    _write_json(output / "acquisition-state.json", state)
    _write_json(output / "source-manifest.json", manifest)
    return manifest


def _catalog_dates(inventory: dict) -> list[str]:
    if inventory.get("export_bounds_from_provider") is not True:
        return [item["date"] for item in inventory["days"]]
    return [day.isoformat() for day in first_of_month_dates(
        date.fromisoformat(inventory["export_start"]), date.fromisoformat(inventory["export_end_exclusive"]),
    )]


def _has_partitions(output: Path, day: str) -> bool:
    return all((output / kind / f"{day}.parquet").is_file() for kind in ("books", "trades"))


def _import_day(day: str, source: Path, output: Path, files: dict) -> dict:
    start = int(datetime.fromisoformat(day + "T00:00:00+00:00").timestamp()) * 1_000_000
    with TemporaryDirectory(prefix=f".{day}-", dir=output) as directory:
        temporary = Path(directory) / "session"
        import_window(source, temporary, start, start + DAY_NS // 1000, INTERVAL_MS, f"{day}/")
        manifest = json.loads((temporary / "source-manifest.json").read_text(encoding="utf-8"))
        for kind in ("books", "trades"):
            (temporary / kind / "archive.parquet").replace(output / kind / f"{day}.parquet")
    return {**manifest, "date": day, "status": "imported", "files": files}


def _print_summary(manifest: dict) -> None:
    print(f"Imported {len(manifest['sample_days'])}/{manifest['candidate_dates']} dates, "
          f"{len(manifest['missing_dates'])} confirmed missing, {len(manifest['pending_dates'])} pending.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("data/tardis-monthly-availability.json"))
    parser.add_argument("--output", type=Path, default=Path("data/archive-monthly"))
    parser.add_argument("--scratch", type=Path, default=Path("data/tardis-monthly-raw"))
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--local-only", action="store_true", help="Import raw pairs already present under --scratch")
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    for kind in ("books", "trades"):
        (args.output / kind).mkdir(parents=True, exist_ok=True)
    with (args.output / ".acquisition.lock").open("a") as lock:
        from fcntl import LOCK_EX, LOCK_NB, flock

        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another acquisition process is writing this archive.\n")
        return _acquire(args, inventory)


def _acquire(args, inventory: dict) -> int:
    selected_dates = [item["date"] for item in inventory["days"]]
    if selected_dates != sorted(set(selected_dates)) or not set(selected_dates) <= set(_catalog_dates(inventory)):
        raise ValueError("Acquisition dates must be unique, chronological, and inside the export window")
    state_path = args.output / "acquisition-state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"dates": {}}
    access_mode = "key" if os.environ.get("TARDIS_API_KEY") else "public"
    retry_at = state.get("retry_at", {}).get(access_mode)
    deferred = retry_at and datetime.fromisoformat(retry_at) > datetime.now(timezone.utc)
    no_network = args.local_only or deferred
    for selected_day in selected_dates:
        day = date.fromisoformat(selected_day)
        if day.day != 1:
            raise ValueError(f"Inventory date is not a first-of-month sample: {day}")
        day = day.isoformat()
        previous = state["dates"].get(day, {})
        if previous.get("status") == "missing":
            continue
        if previous.get("status") == "imported" and _has_partitions(args.output, day):
            continue
        state["dates"].pop(day, None)
        source = args.scratch / day
        if no_network and not all((source / f"{kind}.csv.gz").is_file() for kind in DATA_TYPES):
            continue
        source.mkdir(parents=True, exist_ok=True)
        archives = {
            kind: record for kind, record in previous.get("files", {}).items()
            if previous.get("status") == "pending" and record.get("missing")
        }
        for kind in DATA_TYPES:
            path = source / f"{kind}.csv.gz"
            url = f"{BASE_URL}/{kind}/{day.replace('-', '/')}/BTC-USD.csv.gz"
            if archives.get(kind, {}).get("missing") and not path.is_file():
                continue
            if not no_network:
                try:
                    present = _download(url, path)
                except TransferDeferred as exc:
                    retry_at = exc.retry_at.isoformat()
                    state.setdefault("retry_at", {})[access_mode] = retry_at
                    no_network = deferred = True
                    print(f"{day} {kind}: {exc}", flush=True)
                    break
                if not present:
                    archives[kind] = {"url": url, "missing": "HTTP 404/410"}
                    continue
            try:
                archives[kind] = {"url": url, **_verified_archive(path)}
            except (gzip.BadGzipFile, EOFError):
                path.rename(path.with_suffix(path.suffix + ".invalid"))
                raise ValueError(f"Invalid or incomplete gzip archive. Re-run acquisition to fetch {url}") from None
            if not archives[kind]["has_rows"]:
                archives[kind]["missing"] = "empty gzip archive"
        if len(archives) < len(DATA_TYPES):
            state["dates"][day] = {"date": day, "status": "pending", "files": archives}
        elif any(item.get("missing") for item in archives.values()):
            state["dates"][day] = {"date": day, "status": "missing", "files": archives}
        else:
            print(f"{day}: importing both verified archives", flush=True)
            state["dates"][day] = _import_day(day, source, args.output, archives)
        _save_state(args.output, inventory, state)
        if not args.keep_raw and state["dates"].get(day, {}).get("status") == "imported":
            for kind in DATA_TYPES:
                (source / f"{kind}.csv.gz").unlink(missing_ok=True)
            if not any(source.iterdir()):
                source.rmdir()
    manifest = _save_state(args.output, inventory, state)
    _print_summary(manifest)
    selected_pending = set(selected_dates).intersection(manifest["pending_dates"])
    if deferred and selected_pending and not args.local_only:
        print(f"Next public transfer attempt after {retry_at}." if access_mode == "public" else f"Retry after {retry_at}.")
        return 75
    return int(bool(selected_pending) and not args.local_only)


if __name__ == "__main__":
    raise SystemExit(main())
