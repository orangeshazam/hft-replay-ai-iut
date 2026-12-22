import argparse
import asyncio
import tomllib
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hft")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-config", help="validate the project configuration")
    check.add_argument("--config", type=Path, default=Path("config.toml"))
    capture = commands.add_parser("capture", help="record public market data")
    capture.add_argument("--config", type=Path, default=Path("config.toml"))
    capture.add_argument("--output", type=Path, default=Path("data/raw"))
    capture.add_argument("--duration-seconds", type=float)
    train = commands.add_parser("train", help="train and compare models on captured data")
    train.add_argument("--config", type=Path, default=Path("config.toml"))
    train.add_argument("--data", type=Path, default=Path("data/main"))
    train.add_argument("--output", type=Path, default=Path("artifacts/3s"))
    train.add_argument("--horizon", type=int, choices=(1, 3, 5), default=3)
    train.add_argument("--threshold-bps", type=float, default=0.1)
    args = parser.parse_args(argv)
    try:
        with args.config.open("rb") as config_file:
            config = tomllib.load(config_file)
        market = config["market"]
        interval = market["snapshot_interval_ms"]
        horizons = config["experiment"]["horizons_seconds"]
        if interval <= 0 or not horizons or any(h <= 0 or h * 1000 % interval for h in horizons):
            raise ValueError("each positive horizon must align with the positive snapshot interval")
        if config["experiment"]["primary_horizon_seconds"] not in horizons:
            raise ValueError("the primary horizon must be included in horizons_seconds")
        if market["depth"] < 1:
            raise ValueError("book depth must be positive")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    if args.command == "check-config":
        print(f"{market['product']}: {interval} ms snapshots, forecast horizons {horizons} s")
        return 0
    if args.command == "train":
        from .training import train_experiment

        results = train_experiment(args.data, args.output, args.horizon, args.threshold_bps)
        print(f"Selected {results['selected_model']} for {args.horizon}s. Results: {args.output / 'results.json'}")
        return 0
    from .collector import run_capture

    if args.duration_seconds is not None and args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive")
    print(f"Capturing {market['product']} into {args.output}")
    asyncio.run(run_capture(config, args.output, args.duration_seconds))
    return 0
