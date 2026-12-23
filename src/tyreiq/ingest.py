"""Collect FastF1 race timing and weather, with per-race checkpoints."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import fastf1
import pandas as pd
from fastf1.exceptions import DataNotLoadedError

LOG = logging.getLogger(__name__)

LAP_FIELDS = (
    "Driver", "DriverNumber", "Team", "LapNumber", "LapTime", "Stint", "Compound",
    "TyreLife", "FreshTyre", "PitOutTime", "PitInTime", "TrackStatus", "IsAccurate",
    "Deleted", "FastF1Generated", "LapStartTime", "Position",
)


@dataclass(frozen=True)
class Race:
    year: int
    round: int
    circuit: str
    length_km: float

    @property
    def id(self) -> str:
        return f"{self.year}-{self.round:02d}"


def load_catalogue(path: Path) -> list[Race]:
    records = [Race(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))["races"]]
    if not records or len({race.id for race in records}) != len(records):
        raise ValueError("The catalogue must contain at least one race and unique year/round pairs.")
    if any(race.length_km <= 0 or race.round < 1 or not race.circuit for race in records):
        raise ValueError("Each entry needs a circuit, positive lap length, and positive round.")
    return records


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as pending:
        temporary = Path(pending.name)
    try:
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def attach_start_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    fields = ["TrackTemp", "AirTemp", "Rainfall"]
    available = weather.reindex(columns=["Time", *fields]).dropna(subset=["Time"])
    valid = laps.dropna(subset=["LapStartTime"])
    if available.empty or valid.empty:
        return laps.assign(**{field: None for field in fields})
    valid = valid[["LapStartTime"]].astype({"LapStartTime": "timedelta64[ns]"})
    available = available.astype({"Time": "timedelta64[ns]"})
    joined = pd.merge_asof(
        valid.sort_values("LapStartTime").assign(row=lambda df: df.index),
        available.sort_values("Time"),
        left_on="LapStartTime",
        right_on="Time",
        direction="backward",
        tolerance=pd.Timedelta(minutes=3),
    ).set_index("row")
    return laps.join(joined[fields])


def fetch_race(race: Race) -> pd.DataFrame:
    session = fastf1.get_session(race.year, race.round, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=True)
    try:
        laps = pd.DataFrame(session.laps).reindex(columns=LAP_FIELDS).reset_index(drop=True)
    except DataNotLoadedError as error:
        raise ValueError("Race timing is unavailable. Newer races can require FastF1 sign-in.") from error
    if laps.empty or laps["LapTime"].isna().all():
        raise ValueError(f"{race.id} has no available lap timing.")
    try:
        weather = pd.DataFrame(session.weather_data)
    except DataNotLoadedError:
        LOG.warning("Weather is unavailable for %s", race.id)
        weather = pd.DataFrame()
    laps = attach_start_weather(laps, weather)
    try:
        race_laps = session.total_laps
    except DataNotLoadedError:
        race_laps = None
    if not pd.notna(race_laps) or race_laps < laps["LapNumber"].max():
        race_laps = laps["LapNumber"].max()
    return laps.assign(
        race_id=race.id,
        year=race.year,
        round=race.round,
        event=str(session.event["EventName"]),
        circuit=race.circuit,
        length_km=race.length_km,
        race_laps=int(race_laps),
    )


def ingest_races(races: list[Race], root: Path, refresh: bool = False) -> list[Path]:
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache))
    paths, failures = [], []
    for race in races:
        path = root / "raw" / f"{race.id}.parquet"
        if refresh or not path.exists():
            LOG.info("Fetching %s at %s", race.id, race.circuit)
            try:
                write_parquet(fetch_race(race), path)
            except Exception:
                LOG.exception("Unable to ingest %s", race.id)
                failures.append(race.id)
                continue
        paths.append(path)
    if failures:
        raise RuntimeError(f"Data unavailable for {', '.join(failures)}. Successful races were cached.")
    return paths
