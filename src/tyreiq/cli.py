"""TyreIQ command-line workflows."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from tyreiq.features import prepare_laps
from tyreiq.ingest import ingest_races, load_catalogue, write_parquet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Fetch and clean historical race laps")
    ingest.add_argument("--catalogue", type=Path, default=Path("configs/races.json"))
    ingest.add_argument("--data", type=Path, default=Path("data"))
    ingest.add_argument("--refresh", action="store_true")
    ingest.add_argument("--race", action="append", help="Restrict ingestion to a YYYY-RR race ID")
    train = commands.add_parser("train", help="Cross-validate, calibrate, and evaluate models")
    train.add_argument("--data", type=Path, default=Path("data"))
    train.add_argument("--output", type=Path, default=Path("artifacts"))
    train.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    train.add_argument("--no-tracking", action="store_true")
    return parser


def main() -> None:
    import pandas as pd

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "ingest":
        races = load_catalogue(args.catalogue)
        if args.race:
            unknown = set(args.race).difference(race.id for race in races)
            if unknown:
                parser.error(f"Unknown race IDs: {', '.join(sorted(unknown))}")
            races = [race for race in races if race.id in args.race]
        # Keep batch ingestion noninteractive. FastF1's own CLI handles sign-in separately.
        original_stdin = sys.stdin
        try:
            with open(os.devnull, encoding="utf-8") as noninteractive:
                sys.stdin = noninteractive
                paths = ingest_races(races, args.data, args.refresh)
        finally:
            sys.stdin = original_stdin
        laps, quality = prepare_laps(pd.concat(map(pd.read_parquet, paths), ignore_index=True))
        if laps.empty:
            parser.error("No representative green-flag laps survived cleaning.")
        # A targeted ingest should never overwrite the multi-race training dataset.
        suffix = f"-{'_'.join(sorted(set(args.race)))}" if args.race else ""
        write_parquet(quality, args.data / f"quality{suffix}.parquet")
        write_parquet(laps, args.data / f"laps{suffix}.parquet")
        print(f"Retained {len(laps):,} representative laps from {laps['race_id'].nunique()} races.")
        return

    from tyreiq.training import run_training

    run_training(args.data, args.output, None if args.no_tracking else args.tracking_uri)


if __name__ == "__main__":
    main()
