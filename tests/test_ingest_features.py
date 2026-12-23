import numpy as np
import pandas as pd

from tyreiq.features import crossing_gap, prepare_laps
from tyreiq.ingest import attach_start_weather


def test_weather_at_lap_start_ignores_future_and_stale_samples():
    starts = pd.to_timedelta([30, 70, 320, None], unit="s").as_unit("us")
    laps = pd.DataFrame({"LapStartTime": starts})
    weather = pd.DataFrame({
        "Time": pd.to_timedelta([60, 120], unit="s"),
        "TrackTemp": [42.0, 43.0], "AirTemp": [21.0, 22.0], "Rainfall": [False, True],
    })
    sampled = attach_start_weather(laps, weather)
    assert sampled["TrackTemp"].isna().tolist() == [True, False, True, True]
    assert sampled.loc[1, "TrackTemp"] == 42


def test_crossing_gap_uses_only_the_latest_prior_other_driver_in_race():
    raw = pd.DataFrame({
        "race_id": ["a", "a", "a", "a", "b"],
        "Driver": ["VER", "NOR", "VER", "NOR", "VER"],
        "LapStartTime": pd.to_timedelta([90, 92, 100, 140, 141], unit="s"),
    })
    np.testing.assert_allclose(
        crossing_gap(raw), [np.nan, 2, 8, 15, np.nan], equal_nan=True,
    )


def test_filter_ledger_and_stint_progress_use_unfiltered_lap_numbers():
    n = 9
    index = np.arange(1, n + 1)
    laps = pd.DataFrame({
        "LapNumber": index, "race_laps": 10, "TyreLife": index + 2, "Stint": 1,
        "Compound": ["MEDIUM"] * 8 + ["INTERMEDIATE"],
        "LapTime": pd.to_timedelta([90] * n, unit="s"),
        "PitOutTime": pd.to_timedelta([None] * n), "PitInTime": pd.to_timedelta([None] * n),
        "LapStartTime": pd.to_timedelta(index * 95, unit="s"),
        "IsAccurate": [True, True, True, True, False, True, True, True, True],
        "TrackStatus": ["1", "1", "1", "14", "1", "1", "1", "1", "1"],
        "FastF1Generated": False, "Deleted": [False] * 6 + [True, False, False],
        "Driver": "VER", "Team": "Red Bull Racing", "race_id": "2025-03",
        "year": 2025, "round": 3, "event": "Japanese Grand Prix", "FreshTyre": False,
        "circuit": "Suzuka", "length_km": 5.807, "Position": 1,
        "TrackTemp": 37, "AirTemp": 23, "Rainfall": [False] * 7 + [True, False],
    })
    laps.loc[2, "PitInTime"] = pd.Timedelta(seconds=350)
    clean, ledger = prepare_laps(laps)
    assert clean["lap_number"].tolist() == [2, 6]
    assert clean["stint_lap"].tolist() == [2, 6]
    assert clean["tyre_age"].tolist() == [4, 8]
    assert clean["remaining_km"].iloc[1] == 5 * 5.807
    assert ledger.set_index("reason")["laps"].to_dict() == {
        "deleted or generated": 1, "invalid timing": 1, "kept": 2,
        "non-green or unknown": 1, "opening lap": 1, "pit-in or pit-out": 1,
        "wet or unsupported compound": 2,
    }
