"""Train on race groups and publish a coherent set of versioned research artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from tyreiq.features import FEATURES, TARGET
from tyreiq.forecast import (
    COVERAGE,
    add_intervals,
    calibrate,
    coverage_report,
    horizon_bucket,
    match_actual,
    project,
    sustained_residuals,
)
from tyreiq.ingest import write_parquet
from tyreiq.interpret import FORMULA, explain, tyre_association
from tyreiq.models import SEED, candidates, partition_races, pipeline, scores

LOG = logging.getLogger(__name__)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def data_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def track(uri: str, report: dict, directory: Path) -> str:
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("TyreIQ")
    with mlflow.start_run(run_name=f"race-evaluation-{directory.name}") as run:
        mlflow.log_params({
            "selected_model": report["selected_model"],
            "seed": SEED,
            "data_sha256": report["data_sha256"],
            "target_coverage": COVERAGE,
            "development_races": ",".join(report["split"]["development"]),
            "calibration_races": ",".join(report["split"]["calibration"]),
            "test_races": ",".join(report["split"]["test"]),
        })
        for row in report["models"]:
            prefix = row["model"].lower().replace(" ", "_")
            mlflow.log_metrics({
                f"{prefix}.{key}": value for key, value in row.items() if key != "model"
            })
        for row in report["coverage"]:
            suffix = row["bucket"].replace("–", "_")
            mlflow.log_metric(f"interval_coverage_{suffix}", row["coverage"])
        mlflow.log_artifacts(str(directory))
        return run.info.run_id


def run_training(data: Path, output: Path, tracking_uri: str | None) -> Path:
    path = data / "laps.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run 'tyreiq ingest' first.")
    laps = pd.read_parquet(path)
    split = partition_races(laps)
    development, calibration, test = [
        laps.loc[laps["race_id"].isin(ids)].reset_index(drop=True)
        for ids in (split.development, split.calibration, split.test)
    ]
    predictors = list(FEATURES)
    folds = list(GroupKFold(n_splits=min(5, len(split.development))).split(
        development, groups=development["race_id"],
    ))
    models, oof_predictions, comparison = {}, {}, []
    test_predictions = {}
    for name, estimator in candidates().items():
        LOG.info("Evaluating %s over %d grouped folds", name, len(folds))
        oof = np.empty(len(development))
        for train_index, valid_index in folds:
            train_fold = development.iloc[train_index]
            validation = development.iloc[valid_index]
            fold_model = pipeline(estimator.__class__(**estimator.get_params()))
            fold_model.fit(train_fold[predictors], train_fold[TARGET])
            oof[valid_index] = fold_model.predict(validation[predictors])
        models[name] = pipeline(estimator).fit(development[predictors], development[TARGET])
        test_pred = models[name].predict(test[predictors])
        oof_predictions[name] = oof
        test_predictions[name] = test_pred
        comparison.append({
            "model": name,
            **{f"cv_{k}": v for k, v in scores(development, oof).items()},
            **{f"test_{k}": v for k, v in scores(test, test_pred).items()},
        })
    comparison.sort(key=lambda row: row["cv_race_mae"])
    selected = comparison[0]["model"]
    model = models[selected]
    LOG.info("Selected %s by development macro race MAE", selected)

    calibration_forecast = project(model, calibration, development)
    widths = calibrate(match_actual(calibration_forecast, calibration))
    forecast = add_intervals(project(model, test, development), widths)
    matched = match_actual(forecast, test)
    measured_coverage = coverage_report(matched)
    forecast_metrics = [
        {"bucket": str(bucket), "pairs": len(group),
         **scores(group, group["prediction"].to_numpy())}
        for bucket, group in matched.groupby(horizon_bucket(matched["horizon"]), observed=True)
        if len(group) >= 2
    ]
    validated = pd.concat([
        development.assign(prediction=oof_predictions[selected], evaluation="Grouped CV"),
        calibration.assign(prediction=model.predict(calibration[predictors]),
                           evaluation="Calibration"),
        test.assign(prediction=test_predictions[selected], evaluation="Held-out"),
    ], ignore_index=True)
    diagnostics = sustained_residuals(validated)

    coefficients, stats_note = tyre_association(development)
    shap_values = explain(model, development, test)
    directory = output / "runs" / uuid4().hex[:12]
    directory.mkdir(parents=True)
    report = {
        "schema_version": 1,
        "selected_model": selected,
        "split": asdict(split),
        "validation_folds": [sorted(development.iloc[val]["race_id"].unique())
                             for _, val in folds],
        "models": comparison,
        "interval_target": COVERAGE,
        "interval_half_width_seconds": widths,
        "coverage": measured_coverage,
        "forecast_metrics": forecast_metrics,
        "stats_formula": FORMULA,
        "stats_note": stats_note,
        "coefficients": coefficients,
        "data_sha256": data_digest(path),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in
                     ("fastf1", "pandas", "scikit-learn", "xgboost", "shap", "statsmodels")},
    }
    write_parquet(diagnostics, directory / "predictions.parquet")
    write_parquet(forecast, directory / "forecasts.parquet")
    write_parquet(shap_values, directory / "shap.parquet")
    quality_path = data / "quality.parquet"
    if quality_path.is_file():
        write_parquet(pd.read_parquet(quality_path), directory / "quality.parquet")
    joblib.dump(model, directory / "model.joblib", compress=3)
    write_json(directory / "evaluation.json", report)
    if tracking_uri:
        report["mlflow_run_id"] = track(tracking_uri, report, directory)
        write_json(directory / "evaluation.json", report)

    pending = output / f".latest-{directory.name}.json"
    write_json(pending, {"run": directory.name})
    pending.replace(output / "latest.json")
    print(f"Published {selected} and evaluation artifacts to {directory}")
    return directory
