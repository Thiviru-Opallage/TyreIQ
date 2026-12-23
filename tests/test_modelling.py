import numpy as np
import pandas as pd
import pytest

from tyreiq.features import FEATURES
from tyreiq.forecast import (
    add_intervals,
    calibrate,
    match_actual,
    project,
    sustained_residuals,
)
from tyreiq.interpret import explain
from tyreiq.models import candidates, partition_races, pipeline, scores


def lap_features(n=40):
    age = np.arange(1, n + 1)
    return pd.DataFrame({
        "race_id": "2025-03", "race_laps": n, "lap_number": age,
        "length_km": 5, "remaining_km": (n - age + 1) * 5,
        "tyre_age": age, "stint_lap": age, "stint": 1,
        "track_temp": 35 + np.sin(age), "air_temp": 25 + np.cos(age),
        "crossing_gap": 2 + age % 3, "compound": "HARD", "driver": "VER",
        "team": "Red Bull Racing", "circuit": "Suzuka",
        "lap_seconds": 90 + age * 0.14 + np.sin(age) * 0.1,
    })


def test_partition_uses_whole_disjoint_races_and_reserves_final_season():
    race_ids = [f"{year}-{number:02d}" for year in (2023, 2024, 2025) for number in (3, 5, 6)]
    laps = pd.DataFrame({"race_id": race_ids, "year": [int(r[:4]) for r in race_ids]})
    split = partition_races(pd.concat([laps, laps]))
    assert set(split.test) == {"2025-03", "2025-05", "2025-06"}
    assert set(split.calibration) == {"2024-05", "2024-06"}
    assert len(set(split.development + split.calibration + split.test)) == len(race_ids)
    with pytest.raises(ValueError, match="seven"):
        partition_races(laps.head(6))


def test_two_season_partition_keeps_recent_races_for_calibration():
    race_ids = [f"{year}-{number:02d}" for year in (2021, 2022) for number in range(1, 8)]
    laps = pd.DataFrame({"race_id": race_ids, "year": [int(r[:4]) for r in race_ids]})
    split = partition_races(laps)
    assert split.calibration == ("2022-03", "2022-04")
    assert split.test == ("2022-05", "2022-06", "2022-07")


@pytest.mark.parametrize("name", list(candidates()))
def test_every_regressor_predicts_with_unseen_categories_and_has_shap_values(name):
    data = lap_features()
    features = list(FEATURES)
    model = pipeline(candidates()[name]).fit(data[features], data["lap_seconds"])
    unseen = data.assign(driver="NOR")
    predict = model.predict(unseen[features])
    assert np.isfinite(predict).all()
    assert set(scores(unseen, predict)) == {"mae", "rmse", "r2", "race_mae"}
    shap_values = explain(model, data, unseen.head(6))
    assert len(shap_values) == 6
    assert np.isfinite(shap_values[features].to_numpy()).all()


def test_project_only_changes_lap_age_stint_progress_and_distance():
    class ToyModel:
        def predict(self, frame):
            return frame["tyre_age"].to_numpy() * 0.2 + frame["remaining_km"] / 100

    data = lap_features()
    projection = project(ToyModel(), data.iloc[[4, 38]], data, horizon=3)
    assert projection["origin_lap"].tolist() == [5] * 3
    assert projection["lap_number"].tolist() == [6, 7, 8]
    np.testing.assert_allclose(projection["age_delta"], [0.2, 0.4, 0.6])
    np.testing.assert_allclose(np.diff(projection["prediction"]), [0.15, 0.15])

    actual = data.copy()
    actual.loc[actual["lap_number"].eq(7), "stint"] = 2
    assert match_actual(projection, actual)["lap_number"].tolist() == [6, 8]


def test_calibration_disables_unsupported_horizons():
    matches = pd.DataFrame({
        "horizon": [1] * 36 + [8] * 5,
        "prediction": [90] * 41,
        "lap_seconds": [91] * 36 + [92] * 5,
    })
    widths = calibrate(matches)
    assert widths == {"1–3": 1.0}
    with_bands = add_intervals(matches, widths)
    assert with_bands["lower"].iloc[0] == 89
    assert pd.isna(with_bands["upper"].iloc[-1])


def test_sustained_dropoff_requires_consecutive_slow_race_laps():
    observed = lap_features(12)
    observed["prediction"] = observed["lap_seconds"]
    observed.loc[[4, 6, 7], "lap_seconds"] += 1.5
    result = sustained_residuals(observed.drop(index=5))
    assert result.loc[result["dropoff"], "lap_number"].tolist() == [8]
