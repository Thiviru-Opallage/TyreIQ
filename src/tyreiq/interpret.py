"""Adjusted descriptive associations and held-out SHAP attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from xgboost import DMatrix, XGBRegressor

from tyreiq.features import CATEGORICAL, FEATURES, NUMERIC

FORMULA = (
    "lap_seconds ~ tyre_age * C(compound) + remaining_100km + C(stint) "
    "+ track_temp + air_temp + crossing_gap + C(driver_race)"
)


def tyre_association(laps: pd.DataFrame) -> tuple[list[dict], str]:
    complete = laps.dropna(subset=["track_temp", "air_temp", "crossing_gap"]).copy()
    if complete["race_id"].nunique() < 3 or complete["compound"].nunique() < 2:
        return [], "Insufficient complete-case support for race-clustered estimation."
    complete["remaining_100km"] = complete["remaining_km"] / 100
    complete["driver_race"] = complete["race_id"] + "/" + complete["driver"]
    fitted = smf.ols(FORMULA, data=complete).fit(
        cov_type="cluster", cov_kwds={"groups": complete["race_id"]}, use_t=True,
    )
    coefficients = []
    for compound in sorted(complete["compound"].unique()):
        contrast = pd.Series(0.0, index=fitted.params.index)
        contrast["tyre_age"] = 1
        interaction = f"tyre_age:C(compound)[T.{compound}]"
        if interaction in contrast:
            contrast[interaction] = 1
        test = fitted.t_test(contrast.to_numpy())
        interval = np.asarray(test.conf_int())[0]
        if np.isfinite(interval).all():
            coefficients.append({
                "compound": compound, "seconds_per_lap": float(test.effect.item()),
                "lower": float(interval[0]), "upper": float(interval[1]),
                "laps": int(len(complete)), "race_clusters": int(complete["race_id"].nunique()),
            })
    note = (
        f"{len(complete):,} complete laps across {complete['race_id'].nunique()} race clusters. "
        f"Design rank {fitted.model.rank}/{len(fitted.params)}. "
        "Race-clustered intervals are approximate with few clusters. "
        "Driver-by-race effects absorb constant driver, car and circuit differences."
    )
    return coefficients, note


def explain(model: Pipeline, development: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    import shap

    prep = model.named_steps["features"]
    regressor = model.named_steps["regression"]
    sample = test.sample(n=min(240, len(test)), random_state=42)
    encoded = prep.transform(sample[list(FEATURES)])
    if isinstance(regressor, XGBRegressor):
        # The final contribution is the bias term, not a feature.
        values = regressor.get_booster().predict(DMatrix(encoded), pred_contribs=True)[:, :-1]
    elif isinstance(regressor, LinearRegression):
        background = development.sample(n=min(100, len(development)), random_state=42)
        explainer = shap.LinearExplainer(regressor, prep.transform(background[list(FEATURES)]))
        values = np.asarray(explainer.shap_values(encoded))
    else:
        explainer = shap.TreeExplainer(regressor)
        values = np.asarray(explainer.shap_values(encoded))
    encoder = prep.named_transformers_["cat"]
    owners = [*NUMERIC]
    for name, categories in zip(CATEGORICAL, encoder.categories_, strict=True):
        owners.extend([name] * len(categories))
    # Sum signed contributions across one-hot columns before taking absolute means.
    grouped = {
        name: values[:, np.array(owners) == name].sum(axis=1)
        for name in FEATURES
    }
    identity = sample[["race_id", "driver", "lap_number"]].rename(
        columns={"driver": "driver_code"},
    ).reset_index(drop=True)
    return pd.concat([identity, pd.DataFrame(grouped)], axis=1)
