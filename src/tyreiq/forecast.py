"""Fixed-origin projections, residual intervals, and sustained pace alerts."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from tyreiq.features import FEATURES, STINT_KEYS, TARGET

HORIZON = 12
COVERAGE = 0.90
BUCKETS = ("1–3", "4–7", "8–12")


def horizon_bucket(horizon: pd.Series) -> pd.Series:
    return pd.cut(horizon, [0, 3, 7, HORIZON], labels=BUCKETS)


def age_limits(reference: pd.DataFrame) -> pd.Series:
    """Restrict projections to the observed 95th age percentile within each context."""
    groups = reference.groupby(["circuit", "compound"])["tyre_age"]
    limits = groups.quantile(0.95)
    return np.floor(limits.loc[groups.size().ge(30)])


def project(
    model: Pipeline,
    origins: pd.DataFrame,
    reference: pd.DataFrame,
    horizon: int = HORIZON,
) -> pd.DataFrame:
    if not 1 <= horizon <= HORIZON:
        raise ValueError(f"Horizon must be between 1 and {HORIZON}.")
    anchors = origins.reset_index(drop=True)
    rows = anchors.loc[anchors.index.repeat(horizon)].reset_index(drop=True).copy()
    rows["origin_lap"] = rows["lap_number"].astype(int)
    rows["origin_age"] = rows["tyre_age"]
    rows["horizon"] = np.tile(np.arange(1, horizon + 1), len(anchors))
    rows["lap_number"] += rows["horizon"]
    rows["tyre_age"] += rows["horizon"]
    rows["stint_lap"] += rows["horizon"]
    max_age = age_limits(reference).reindex(pd.MultiIndex.from_frame(rows[["circuit", "compound"]]))
    allowed = (rows["lap_number"] <= rows["race_laps"]) & (rows["tyre_age"] <= max_age.to_numpy())
    rows = rows.loc[allowed].copy()
    columns = [*STINT_KEYS, "origin_lap", "origin_age", "lap_number", "tyre_age", "horizon",
               "prediction", "age_delta"]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    # Temperature, traffic, team and compound stay at the origin state.
    rows["age_delta"] = model.predict(rows[list(FEATURES)])
    base = anchors.loc[anchors["lap_number"].isin(rows["origin_lap"])].copy()
    base["origin_lap"] = base["lap_number"].astype(int)
    base["base_prediction"] = model.predict(base[list(FEATURES)])
    rows = rows.merge(base[[*STINT_KEYS, "origin_lap", "base_prediction"]],
                      on=[*STINT_KEYS, "origin_lap"], validate="many_to_one")
    rows["age_delta"] -= rows["base_prediction"]
    rows["remaining_km"] -= rows["length_km"] * rows["horizon"]
    rows["prediction"] = model.predict(rows[list(FEATURES)])
    return rows[columns]


def match_actual(projections: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    keys = [*STINT_KEYS, "lap_number"]
    return projections.merge(laps[[*keys, TARGET]], on=keys, validate="many_to_one")


def calibrate(matches: pd.DataFrame) -> dict[str, float]:
    """Empirical absolute-error quantiles on independent calibration races."""
    groups = matches.groupby(horizon_bucket(matches["horizon"]), observed=True)
    widths = {}
    for bucket, frame in groups:
        errors = np.abs(frame[TARGET].to_numpy() - frame["prediction"].to_numpy())
        if len(errors) >= 30:
            rank = min(len(errors), math.ceil((len(errors) + 1) * COVERAGE))
            widths[str(bucket)] = float(np.partition(errors, rank - 1)[rank - 1])
    if not widths:
        raise ValueError("Calibration needs at least 30 matched projections in a horizon bucket.")
    return widths


def add_intervals(projections: pd.DataFrame, widths: dict[str, float]) -> pd.DataFrame:
    radius = horizon_bucket(projections["horizon"]).astype(object).map(widths).astype(float)
    return projections.assign(
        lower=projections["prediction"] - radius,
        upper=projections["prediction"] + radius,
    )


def coverage_report(matches: pd.DataFrame) -> list[dict]:
    available = matches.dropna(subset=["lower", "upper"]).copy()
    available["covered"] = available[TARGET].between(available["lower"], available["upper"])
    available["bucket"] = horizon_bucket(available["horizon"])
    return (
        available.groupby("bucket", observed=True)
        .agg(pairs=("covered", "size"), coverage=("covered", "mean"))
        .reset_index()
        .to_dict(orient="records")
    )


def sustained_residuals(predictions: pd.DataFrame) -> pd.DataFrame:
    """Flag the second consecutive slow residual relative to the previous four."""
    laps = predictions.sort_values([*STINT_KEYS, "lap_number"]).copy()
    laps["residual"] = laps[TARGET] - laps["prediction"]
    group = laps.groupby(STINT_KEYS)
    baseline = group["residual"].transform(lambda values: values.shift().rolling(4).median())
    slow = laps["residual"].sub(baseline).ge(0.7)
    adjacent = group["lap_number"].diff().eq(1)
    prior_slow = slow.groupby([laps[key] for key in STINT_KEYS]).shift(fill_value=False)
    confirmed = slow & prior_slow & adjacent
    already_confirmed = confirmed.groupby([laps[key] for key in STINT_KEYS]).shift(fill_value=False)
    laps["dropoff"] = confirmed & ~already_confirmed
    return laps
