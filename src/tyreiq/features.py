"""Define the model contract and prepare representative green-flag race laps."""

from __future__ import annotations

import numpy as np
import pandas as pd

COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
NUMERIC = (
    "tyre_age", "stint_lap", "stint", "remaining_km", "length_km",
    "track_temp", "air_temp", "crossing_gap",
)
CATEGORICAL = ("compound", "driver", "team", "circuit")
FEATURES = (*NUMERIC, *CATEGORICAL)
TARGET = "lap_seconds"
STINT_KEYS = ["race_id", "driver", "stint"]


def crossing_gap(frame: pd.DataFrame) -> pd.Series:
    """Seconds since another car last crossed the timing line, capped at 15."""
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, race in frame.groupby("race_id", sort=False):
        starts = race.dropna(subset=["LapStartTime", "Driver"])
        ordered = starts[["LapStartTime", "Driver"]].sort_values("LapStartTime")
        for driver, own in ordered.groupby("Driver", sort=False):
            others = ordered.loc[ordered["Driver"].ne(driver), "LapStartTime"]
            if others.empty:
                continue
            aligned = pd.merge_asof(
                own.assign(row=own.index),
                others.rename("other").to_frame(),
                left_on="LapStartTime",
                right_on="other",
                direction="backward",
                allow_exact_matches=False,
            )
            elapsed = (aligned["LapStartTime"] - aligned["other"]).dt.total_seconds()
            result.loc[aligned["row"]] = elapsed.clip(upper=15).to_numpy()
    return result


def prepare_laps(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return model-ready laps and a mutually exclusive exclusion ledger."""
    laps = raw.reset_index(drop=True).copy()
    reasons = pd.Series("kept", index=laps.index, dtype="string")

    def exclude(mask: pd.Series, reason: str) -> None:
        reasons.loc[mask.fillna(False) & reasons.eq("kept")] = reason

    seconds = laps["LapTime"].dt.total_seconds()
    compound = laps["Compound"].astype("string").str.upper()
    identifiers = ["race_id", "Driver", "Team", "LapNumber", "Stint", "TyreLife", "LapStartTime"]
    exclude(laps[identifiers].isna().any(axis=1), "missing timing or stint metadata")
    exclude(laps["Deleted"].eq(True) | laps["FastF1Generated"].eq(True), "deleted or generated")
    exclude(laps["LapNumber"].le(1), "opening lap")
    exclude(laps["PitInTime"].notna() | laps["PitOutTime"].notna(), "pit-in or pit-out")
    exclude(laps["TrackStatus"].astype("string").fillna("").ne("1"), "non-green or unknown")
    exclude(laps["Rainfall"].eq(True) | ~compound.isin(COMPOUNDS), "wet or unsupported compound")
    exclude(~laps["IsAccurate"].eq(True) | ~seconds.between(40, 240), "invalid timing")
    exclude(
        laps["TyreLife"].lt(1) | laps["Stint"].lt(1) | laps["LapNumber"].gt(laps["race_laps"]),
        "invalid lap or tyre age",
    )

    laps["compound"] = compound
    laps["crossing_gap"] = crossing_gap(laps)
    laps["lap_seconds"] = seconds
    laps = laps.rename(columns={
        "Driver": "driver", "Team": "team", "TyreLife": "tyre_age", "Stint": "stint",
        "LapNumber": "lap_number", "TrackTemp": "track_temp", "AirTemp": "air_temp",
        "Position": "position", "FreshTyre": "fresh_tyre",
    })
    first = laps.groupby(STINT_KEYS)["lap_number"].transform("min")
    laps["stint_lap"] = laps["lap_number"] - first + 1
    laps["race_progress"] = (laps["lap_number"] - 1) / laps["race_laps"]
    # Distance still to run at lap start approximates decreasing fuel load.
    laps["remaining_km"] = (laps["race_laps"] - laps["lap_number"] + 1) * laps["length_km"]
    columns = [
        "race_id", "year", "round", "event", "race_laps", "lap_number", "position",
        "race_progress", "fresh_tyre", *FEATURES, TARGET,
    ]
    feature_data = (
        laps.loc[reasons.eq("kept"), columns]
        .sort_values(["race_id", "driver", "lap_number"])
        .reset_index(drop=True)
    )
    if feature_data.duplicated(["race_id", "driver", "lap_number"]).any():
        raise ValueError("Duplicate driver laps detected. Check the raw race checkpoints.")
    ledger = (
        laps.assign(reason=reasons).groupby(["race_id", "reason"], as_index=False).size()
        .rename(columns={"size": "laps"})
    )
    return feature_data, ledger
