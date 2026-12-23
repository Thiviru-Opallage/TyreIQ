# TyreIQ

TyreIQ is a Formula 1 race pace research application. It combines historical FastF1 timing, race-grouped regression and an interactive Streamlit dashboard to estimate how stint pace changes with tyre age.

![TyreIQ Race Pace Lab banner](assets/slick.webp)

## Run locally

From the repository root with Python 3.11–3.14. The first ingestion needs internet access and caches each finished race, so an interrupted download can resume.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
python -m pip install -e ".[dev,notebooks]"
tyreiq ingest
tyreiq train
python -m streamlit run app.py
```

The dashboard opens at [localhost:8501](http://localhost:8501). The default catalogue covers 14 races across seven circuits in 2021–2022 that are available through FastF1’s public mirror. Select a race, driver and stint to review observed pace. In held-out races, choose a historical lap to project the stint forward and see how the competitive-lap estimate responds to the pace-loss limit.

```bash
# Fetch or refresh one race without replacing the full dataset
tyreiq ingest --race 2022-19
tyreiq ingest --refresh --race 2022-19
# View local experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db
# Explore notebooks, lint and test
jupyter lab notebooks
python -m ruff check .
python -m pytest
```

Use `tyreiq ingest --catalogue path/to/races.json` for a different set of events. Training requires seven eligible races and enough same-stint forecast matches for interval calibration. `tyreiq train --no-tracking` runs without MLflow. A remote tracking server can be set through `--tracking-uri`. `TYREIQ_ARTIFACTS` points the dashboard at an alternate artifact store.

### Newer seasons and Suzuka 2023

The optional `configs/recent_races.json` catalogue includes the 2023 Japanese Grand Prix and races through 2025. For uncached newer timing, sign in to an eligible F1 TV account using FastF1’s local authentication tooling. TyreIQ inherits the library’s authenticated session. [FastF1 release and authentication details](https://github.com/theOehrly/Fast-F1/releases/tag/v3.9.0)

```bash
python -m fastf1 auth f1tv --authenticate
tyreiq ingest --catalogue configs/recent_races.json --data data/recent
tyreiq train --data data/recent --output artifacts/recent
```

Set `TYREIQ_ARTIFACTS=artifacts/recent` before starting Streamlit to explore that run. The first notebook uses `TYREIQ_DATA` to find an alternate data directory.

## Research workflow

- **Race data.** Collect lap timing, driver/team, pit timestamps, tyre ages, compounds, stints, track flags and available weather. Export representative laps and a race-level exclusion ledger.
- **Model evaluation.** Compare linear regression, random forest, gradient boosting and XGBoost using race-grouped development folds, then evaluate on chronological held-out races. Report MAE, RMSE and R², plus equal-weight race MAE.
- **Interpretation.** Fit a Statsmodels model with driver-by-race effects and race-clustered intervals. Examine held-out predictions with SHAP and flag sustained positive lap-time residuals.
- **Stint scenarios.** Extrapolate up to 12 laps within training support. Hold weather and traffic at the selected lap, update race distance, and show empirical prediction bands where calibration data support them.

TyreIQ estimates **pace degradation associated with tyre age**. FastF1 does not provide physical tread wear, fuel mass or the private tyre telemetry required to infer a causal effect.

### Reference evaluation

The public-archive run retained 12,847 representative laps across 14 races. Gradient boosting had the lowest development CV race MAE at 6.15 seconds. On the three held-out races it recorded a 2.92-second lap-start MAE, a 3.91-second RMSE, and R² of 0.77. XGBoost had the lowest test MAE in this sample (0.77 seconds). Model selection used development CV scores throughout.

Fixed-origin forecast intervals covered 44–49% of matched held-out laps across horizon groups against a 90% calibration target. The dashboard reports this shortfall beside the projected range. These intervals are exploratory and do not support operational pit decisions.

## Reproducibility

See [the research methodology](docs/methodology.md) for the data dictionary, partition rules, interval design, and limitations. The [EDA notebook](notebooks/01_race_pace_eda.ipynb) includes a team and compound view that uses Suzuka 2023 when available. The [model review notebook](notebooks/02_model_review.ipynb) reviews held-out residuals, empirical coverage and SHAP.

Training publishes each run to `artifacts/runs/<run-id>/`. The dashboard reads `artifacts/latest.json`, which updates once the run finishes. A run includes a model, evaluation JSON, prediction and forecast tables, SHAP values and the cleaning ledger. Training records the input Parquet digest and library versions. Race timing, caches and generated run artifacts stay local. Only load serialized model files from a trusted run.

## Sources

- [FastF1 timing and telemetry documentation](https://docs.fastf1.dev/core.html)
- [FIA 2023 Japanese Grand Prix media kit](https://www.fia.com/sites/default/files/2023_japanesegp_mediakit.pdf)
- [XGBoost Python API for SHAP contributions](https://xgboost.readthedocs.io/en/release_3.1.0/python/python_api.html)
