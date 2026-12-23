"""Race-group partitions, preprocessor, and regression candidates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from tyreiq.features import CATEGORICAL, NUMERIC, TARGET

SEED = 42


@dataclass(frozen=True)
class RaceSplit:
    development: tuple[str, ...]
    calibration: tuple[str, ...]
    test: tuple[str, ...]


def partition_races(laps: pd.DataFrame) -> RaceSplit:
    races = sorted(laps["race_id"].unique())
    if len(races) < 7:
        raise ValueError("Training requires at least seven races with retained laps.")
    years = laps.groupby("year")["race_id"].nunique()
    latest = str(years.index.max())
    newest = tuple(race for race in races if race.startswith(latest))
    # Keep earlier races from a two-season cohort available for interval calibration.
    if len(years) >= 3 and 2 <= len(newest) <= len(races) - 5:
        test = newest
    else:
        test_size = min(max(2, len(newest) // 2), len(races) - 5)
        test = tuple(races[-test_size:])
    earlier = [race for race in races if race not in test]
    return RaceSplit(tuple(earlier[:-2]), tuple(earlier[-2:]), test)


def candidates() -> dict[str, object]:
    return {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=7, max_features=0.8,
            random_state=SEED, n_jobs=2,
        ),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=160, max_depth=3, min_samples_leaf=8,
            learning_rate=0.06, loss="huber", random_state=SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=220, max_depth=4, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, tree_method="hist", random_state=SEED, n_jobs=2,
        ),
    }


def pipeline(estimator: object) -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), list(NUMERIC)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
    ])
    return Pipeline([("features", preprocess), ("regression", estimator)])


def scores(frame: pd.DataFrame, predictions: np.ndarray) -> dict[str, float]:
    actual = frame[TARGET]
    errors = pd.DataFrame({
        "race_id": frame["race_id"].to_numpy(),
        "absolute_error": np.abs(actual.to_numpy() - predictions),
    })
    return {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(root_mean_squared_error(actual, predictions)),
        "r2": float(r2_score(actual, predictions)),
        "race_mae": float(errors.groupby("race_id")["absolute_error"].mean().mean()),
    }
