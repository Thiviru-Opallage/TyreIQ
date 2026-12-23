# Research methodology

## Target and scope

The target is an absolute, timed race lap in seconds under representative green-flag, dry-compound conditions. Model estimates made at lap start use information available at that point within the historical record. The fixed-origin forecast is conditional on continuing on the same set. It assumes representative green-flag running for the projected laps.

The default sample revisits seven circuits across the 2021 and 2022 seasons. The optional authenticated catalogue revisits four circuits from 2022 through 2025. Repeated tracks provide limited evidence about entirely new circuits. Circuit lengths come from event layouts and are used as an approximate distance scale. The model does not include corner load, local grip, tyre construction or deflection.

## Data and quality

FastF1 loads timing, race control and weather for each race. Raw Parquet checkpoints preserve DriverNumber, pit-in/pit-out timestamps, flag strings, FreshTyre and quality fields even though some are omitted from model inputs. Each discarded row receives its first applicable exclusion reason.

| Field | Meaning |
| --- | --- |
| `lap_seconds` | Recorded lap duration in seconds |
| `tyre_age` | FastF1 TyreLife, including prior use when recorded |
| `stint_lap` | Race laps since the earliest timing row in this driver stint, including filtered laps |
| `stint`, `compound` | Driver stint number and event-relative slick compound label |
| `race_progress` | Fraction of race laps elapsed at lap start |
| `remaining_km` | Laps remaining including the current lap, multiplied by circuit length |
| `length_km`, `circuit` | Layout length and circuit identity |
| `track_temp`, `air_temp` | Most recent sample at lap start, within three minutes |
| `crossing_gap` | Gap to the most recent crossing by a different driver, capped at 15 seconds |
| `driver`, `team` | Categorical identities observed in the race |
| `position` | Recorded position, retained for audit and excluded from modelling |

Cleaning requires a full timing identity, valid lap and stint progression, accurate timing between 40 and 240 seconds, and a flag string of exactly `1`. Opening laps, pit-in and pit-out laps, deleted/generated laps, reported rain at lap start and unsupported compounds are excluded. Unknown weather is retained when other rules allow. FastF1 timing accuracy and recorded flags can miss some interruptions or driver errors. Slow green-flag laps within the broad timing bounds remain in the sample to retain potential pace drop-offs.

The crossing gap uses timing-line crossings before the current lap start. It can pick up lapped cars or pit-lane crossings and provides no information about dirty air during the lap. Distance to finish is a surrogate for fuel consumption. The model does not estimate absolute fuel mass and cannot observe fuel saving, engine modes, or aerodynamic damage. Soft, Medium and Hard refer to the event-relative labels, and may represent different physical compounds at different events.

## Evaluation

Races are sorted by season and round. For catalogues spanning at least three seasons, the latest season becomes the test block when it has at least two races and leaves five earlier races. Otherwise, the latest half-season is reserved for testing, with a minimum of two test races and at least five pre-test races. The last two pre-test races calibrate intervals. The remaining development races enter up to five GroupKFold splits. Encoding, scaling and median imputation fit independently inside each fold. Calibration races and test races never fit the selected model.

The selected model minimises the mean of individual development-race MAEs. Also report pooled MAE and RMSE in seconds, and pooled R². Absolute lap-time R² is influenced strongly by differences among circuits. Holdout model scores compare lap-start predictions. A separate fixed-origin evaluation reports errors by horizon using subsequent representative laps within the same stint. The dashboard labels grouped CV, calibration and held-out lap-start estimates distinctly.

## Forecasts and uncertainty

The projection advances tyre age, laps on the stint and race distance, retaining the origin's temperature, traffic, compound, driver and team. Forecasts stop at race finish, 12 laps ahead, or the development 95th percentile of age for the circuit and compound. The percentile requires at least 30 development examples in that context. Historical targets are matched only within the same race, driver and stint.

Age-related pace change is the difference between the origin prediction and a model evaluation with only tyre age and stint progression advanced. This also holds fuel-distance constant. The competitive-lap estimate counts projected laps prior to the first pace-loss-limit crossing. If it never crosses within the simulated horizon, this is a lower bound. Variation in stint progression, strategy and tyre management can still influence the estimated change.

For each horizon group (1–3, 4–7 and 8–12 laps), calibration uses the empirical 90% absolute prediction-error quantile with a finite-sample rank adjustment. A group needs at least 30 matches. Symmetric bands are evaluated independently on later races and dashboard coverage reports the fraction of matched laps inside them. These bands are marginal, not simultaneous across a stint. Overlapping trajectories, repeated drivers and weather changes reduce the effective number of independent observations. Coverage may vary across races and compounds.

## Statistical model and diagnostics

The development-only OLS model interacts compound and age and adjusts for remaining distance, stint number, track/air temperature, crossing gap, and driver-by-race effects. The analysis uses complete cases and 95% race-clustered t intervals. Clustering on a small number of races produces approximate inference. Age and race progression are strongly related within a stint, and adjustments rely on variation in stint timing and length across drivers. Treat reported slopes as conditional associations.

Residual flags use observed minus predicted lap time. A lap is unusually slow when its residual is at least 0.7 seconds above the median of the previous four representative residuals. The second successive high residual on adjacent race laps confirms a flag. This is a diagnostic heuristic and has no confirmed physical-wear labels.

SHAP is computed on a deterministic sample of held-out laps. One-hot contributions are summed with their signs before computing mean absolute contribution by source feature. XGBoost uses its native exact TreeSHAP contributions, other tree models use the SHAP tree explainer, and the linear model uses the SHAP linear explainer.
