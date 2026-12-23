"""Streamlit interface for TyreIQ research artifacts."""

from __future__ import annotations

import base64
import json
import os
import re
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from tyreiq.charts import age_curve, compounds, lap_pace, shap_bars
from tyreiq.features import COMPOUNDS, FEATURES, STINT_KEYS

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
ARTIFACTS = Path(os.environ.get("TYREIQ_ARTIFACTS", str(ROOT / "artifacts")))
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


@st.cache_data(show_spinner=False)
def read_run(directory: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    report = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    if report.get("schema_version") != 1:
        raise ValueError("This dashboard requires a version 1 TyreIQ artifact.")
    return (
        report,
        pd.read_parquet(directory / "predictions.parquet"),
        pd.read_parquet(directory / "forecasts.parquet"),
        pd.read_parquet(directory / "shap.parquet"),
    )


def active_directory() -> Path:
    manifest = json.loads((ARTIFACTS / "latest.json").read_text(encoding="utf-8"))
    run = manifest["run"]
    if not isinstance(run, str) or not re.fullmatch(r"[0-9a-f]{12}", run):
        raise ValueError("Invalid run identifier in latest.json.")
    return ARTIFACTS / "runs" / run


def header(race_count: int | None) -> None:
    status = f"{race_count} historical races" if race_count else "Formula 1 race analysis"
    artwork = base64.b64encode((ASSETS / "slick.webp").read_bytes()).decode("ascii")
    with st.container(height=270, border=False, key="masthead"):
        st.html(f"""
      <div class="brandbar">
        <div class="wordmark">Tyre<b>IQ</b></div>
        <div class="brand-meta">{status}</div>
      </div>
      <section class="hero" aria-labelledby="hero-title">
        <img src="data:image/webp;base64,{artwork}" width="1520" height="507" alt="">
        <div>
          <div class="section-kicker">Formula 1 · Tyre performance</div>
          <h1 id="hero-title">Race Pace Lab</h1>
          <p>Explore stint degradation and forecast how race pace changes lap by lap.</p>
        </div>
      </section>
        """)


def metric_strip(items: list[tuple[str, str, str]]) -> None:
    cards = [
        f'<div class="stat"><span>{escape(label)}</span><strong>{escape(value)}</strong>'
        f'<small>{escape(note)}</small></div>'
        for label, value, note in items
    ]
    st.html(f'<div class="stat-grid">{"".join(cards)}</div>')


def format_lap(seconds: float) -> str:
    minutes, remainder = divmod(round(seconds * 1000), 60_000)
    return f"{minutes}:{remainder / 1000:06.3f}"


def selected_stint(laps: pd.DataFrame, forecasts: pd.DataFrame) -> tuple[pd.DataFrame, str, int]:
    races = laps[["race_id", "year", "event", "circuit"]].drop_duplicates().sort_values("race_id")
    supported = races.loc[races["race_id"].isin(forecasts["race_id"])]
    default_race = races["race_id"].iloc[-1]
    for circuit in ("Suzuka", "Austin"):
        preferred = supported.loc[supported["circuit"].eq(circuit), "race_id"]
        if not preferred.empty:
            default_race = preferred.iloc[-1]
            break
    else:
        if not supported.empty:
            default_race = supported["race_id"].iloc[-1]
    race_labels = races.set_index("race_id").apply(
        lambda row: f"{row['year']} · {row['event']}", axis=1,
    ).to_dict()
    race_ids = list(race_labels)
    with st.container(key="stint_controls"):
        race_col, driver_col, stint_col, origin_col = st.columns([1.6, 1.2, 1, 1], gap="medium")
        race_id = race_col.selectbox("Race", race_ids, index=race_ids.index(default_race),
                                     format_func=race_labels.get)
        race = laps.loc[laps["race_id"].eq(race_id)]
        drivers = sorted(race["driver"].unique())
        teams = race.drop_duplicates("driver").set_index("driver")["team"]
        driver = driver_col.selectbox(
            "Driver", drivers, index=drivers.index("VER") if "VER" in drivers else 0,
            format_func=lambda code: f"{code} · {teams[code]}", key=f"driver-{race_id}",
        )
        entrant = race.loc[race["driver"].eq(driver)]
        stints = entrant.groupby("stint")["compound"].first()
        options = list(stints.index)
        longest = entrant.groupby("stint").size().idxmax()
        stint_id = stint_col.selectbox(
            "Stint", options, index=options.index(longest),
            format_func=lambda stint: f"{int(stint)} · {stints[stint].title()}",
            key=f"stint-{race_id}-{driver}",
        )
        stint = entrant.loc[entrant["stint"].eq(stint_id)].sort_values("lap_number")
        origins = stint["lap_number"].astype(int).tolist()
        available = forecasts.loc[forecasts["race_id"].eq(race_id)
                                  & forecasts["driver"].eq(driver)
                                  & forecasts["stint"].eq(stint_id), "origin_lap"].unique()
        preferred = origins[(len(origins) - 1) // 3]
        anchor = int(min(available, key=lambda lap: abs(lap - preferred))) if len(available) else preferred
        origin = origin_col.selectbox(
            "Forecast from lap", origins, index=origins.index(anchor),
            format_func=lambda lap: f"Race lap {lap}", key=f"origin-{race_id}-{driver}-{stint_id}",
            disabled=not stint["evaluation"].eq("Held-out").all(),
        )
    return stint, race_id, origin


def forecast_panel(
    stint: pd.DataFrame, projected: pd.DataFrame, view_key: str, coverage: list[dict],
) -> None:
    st.subheader("Stint outlook")
    if projected.empty:
        if stint["evaluation"].iloc[0] != "Held-out":
            st.caption("Calibrated forecasts are shown for held-out races.")
        else:
            st.caption("This origin is too close to the race finish or the supported tyre-age limit.")
        return
    with st.container(key="pace_threshold"):
        threshold = st.slider(
            "Pace-loss limit (s)", 0.2, 2.0, 0.8, step=0.1, key=f"threshold-{view_key}",
            help="The first future lap at or above this estimated age-related pace loss ends the count.",
        )
    exceeded = projected.loc[projected["age_delta"].ge(threshold), "horizon"]
    horizon = int(projected["horizon"].max())
    remaining = int(exceeded.iloc[0]) - 1 if not exceeded.empty else horizon
    display = str(remaining) if not exceeded.empty else f"≥{remaining}"
    st.html(f"""
      <div class="forecast-result"><strong>{display}</strong>
        <span>laps within the pace-loss limit</span></div>
    """)
    last = projected.iloc[-1]
    st.caption(
        f"At +{horizon} laps, estimated age-related change is {last['age_delta']:+.2f} s "
        f"relative to the selected origin."
    )
    if pd.notna(last["lower"]):
        st.caption(f"Lap {int(last['lap_number'])} forecast range: "
                   f"{last['lower']:.2f}–{last['upper']:.2f} s.")
        if coverage:
            rates = [row["coverage"] for row in coverage]
            st.caption(f"Held-out coverage: {min(rates):.0%}–{max(rates):.0%} across horizons.")
    st.plotly_chart(age_curve(projected, threshold), height=150, theme=None, config=PLOT_CONFIG,
                    key="projected-age-change",
                    alt="Estimated change at each future tyre age and the selected pace-loss limit.")
    st.caption("Assumes the same compound, weather and traffic throughout the projection.")


def stint_view(laps: pd.DataFrame, forecasts: pd.DataFrame, coverage: list[dict]) -> str:
    stint, race_id, origin = selected_stint(laps, forecasts)
    first = stint.iloc[0]
    driver, stint_id = first[["driver", "stint"]]
    projected = forecasts.loc[
        forecasts["race_id"].eq(race_id) & forecasts["driver"].eq(driver)
        & forecasts["stint"].eq(stint_id) & forecasts["origin_lap"].eq(origin)
    ].sort_values("horizon")
    spread = stint["tyre_age"].agg(["min", "max"]).astype(int)
    temp = stint["track_temp"].median()
    metric_strip([
        ("Best clean lap", format_lap(stint["lap_seconds"].min()), str(first["team"])),
        ("Tyre age span", f"{spread['min']}–{spread['max']}", str(first["compound"]).title()),
        ("Track temperature", f"{temp:.1f} °C" if pd.notna(temp) else "Unavailable",
         "Median at lap start"),
        ("Representative laps", str(len(stint)), f"{first['evaluation']} predictions"),
    ])
    left, right = st.columns([3, 1.1], gap="medium")
    with left, st.container(border=True, key="pace_panel"):
        title, control = st.columns([2, 1], vertical_alignment="center")
        title.subheader("Lap pace")
        show_interval = control.toggle("Show forecast interval", value=True,
                                       disabled=projected.empty)
        st.caption(f"{driver} · Stint {int(stint_id)} · {first['compound'].title()} compound")
        st.plotly_chart(lap_pace(stint, projected, origin, show_interval), height=342,
                        theme=None, config=PLOT_CONFIG, key="stint-pace",
                        alt="Observed lap time and model estimates across the selected stint.")
    with right, st.container(border=True, key="forecast_panel"):
        forecast_panel(stint, projected, race_id, coverage)
    with st.expander("Lap detail"):
        display = stint[["lap_number", "tyre_age", "lap_seconds", "prediction", "residual", "dropoff"]]
        st.dataframe(display, hide_index=True)
        st.download_button("Download stint CSV", display.to_csv(index=False), "tyreiq-stint.csv",
                           mime="text/csv", on_click="ignore")
    return race_id


def compound_view(laps: pd.DataFrame, race_id: str) -> None:
    event = laps.loc[laps["race_id"].eq(race_id)].iloc[0]
    st.subheader("Compound comparison")
    left, right = st.columns(2)
    scope = left.radio("Sample", ["Selected race", f"All {event['circuit']} races"], horizontal=True)
    available = laps.loc[laps["race_id"].eq(race_id)] if scope == "Selected race" else laps.loc[
        laps["circuit"].eq(event["circuit"])
    ]
    choices = right.multiselect(
        "Compound", list(COMPOUNDS), default=list(COMPOUNDS), format_func=str.title,
    )
    comparison = available.loc[available["compound"].isin(choices)].copy()
    comparison["stint_uid"] = comparison.groupby(STINT_KEYS).ngroup()
    comparison["delta"] = comparison["lap_seconds"] - comparison.groupby("stint_uid")[
        "lap_seconds"
    ].transform(lambda values: values.iloc[:3].median())
    summary = comparison.groupby(["compound", "tyre_age"], as_index=False).agg(
        median_delta=("delta", "median"), laps=("delta", "size"), stints=("stint_uid", "nunique"),
    )
    summary = summary.loc[summary["stints"].ge(3)]
    st.caption("Each stint is centred on its first three representative laps. "
               "Every point includes at least three stints and may reflect different race conditions.")
    if summary.empty:
        st.info("Choose a compound or circuit sample with at least three stints.")
    else:
        st.plotly_chart(compounds(summary), height=378, theme=None, config=PLOT_CONFIG, key="compounds",
                        alt="Median observed pace change by tyre age and compound.")
        with st.expander("Comparison data"):
            st.dataframe(summary, hide_index=True)


def validation_view(report: dict, attributions: pd.DataFrame) -> None:
    st.subheader("Race-based model evaluation")
    st.caption(
        f"{report['selected_model']} led grouped development validation. "
        "Held-out test scores use complete races reserved before model selection."
    )
    model_results = pd.DataFrame(report["models"]).rename(columns={
        "model": "Model", "cv_race_mae": "CV race MAE", "cv_mae": "CV MAE", "cv_rmse": "CV RMSE",
        "cv_r2": "CV R²", "test_mae": "Test MAE", "test_rmse": "Test RMSE", "test_r2": "Test R²",
        "test_race_mae": "Test race MAE",
    })
    st.dataframe(model_results.round(3), hide_index=True)
    if report.get("forecast_metrics"):
        st.subheader("Forecast accuracy by horizon")
        horizon_scores = pd.DataFrame(report["forecast_metrics"]).rename(columns={
            "bucket": "Laps ahead", "pairs": "Matched forecasts", "mae": "MAE",
            "rmse": "RMSE", "r2": "R²", "race_mae": "Race MAE",
        })
        st.dataframe(horizon_scores.round(3), hide_index=True)
    if report["coverage"]:
        st.subheader("Forecast coverage")
        st.caption(f"Calibration target: {report['interval_target']:.0%}. "
                   "Observed coverage is measured on later races.")
        coverage = pd.DataFrame(report["coverage"]).rename(columns={
            "bucket": "Laps ahead", "pairs": "Matched forecasts", "coverage": "Observed coverage",
        })
        coverage["Observed coverage"] = coverage["Observed coverage"].map("{:.1%}".format)
        st.dataframe(coverage, hide_index=True)
    st.subheader("What drives the predictions?")
    ranking = attributions[list(FEATURES)].abs().mean().nlargest(9).sort_values()
    st.plotly_chart(shap_bars(ranking), height=350, theme=None, config=PLOT_CONFIG, key="shap",
                    alt="Mean absolute SHAP contribution for the nine most influential inputs.")
    st.caption("SHAP attributes the model output on a sample of held-out laps. "
               "Feature importance can reflect correlated inputs.")


def methodology_view(report: dict, directory: Path) -> None:
    st.subheader("Adjusted tyre-age association")
    coefficients = pd.DataFrame(report["coefficients"])
    if not coefficients.empty:
        st.dataframe(coefficients.round(4), hide_index=True)
    st.caption(report["stats_note"])
    st.markdown(
        "**Source.** Historical race timing and weather from FastF1. Representative laps require "
        "accurate timing and green flags. Opening laps, pit transitions and wet compounds are excluded.\n\n"
        "**Inputs.** Distance to finish approximates fuel burn. The preceding timing-line crossing "
        "approximates traffic. Fuel mass, tyre temperature and physical tread wear are unavailable.\n\n"
        "**Interpretation.** TyreIQ estimates pace changes associated with tyre age. Race strategy, "
        "driver management and track evolution can influence the result. Forecast bands target 90% "
        "empirical coverage on representative same-stint laps. Residual alerts flag two consecutive "
        "unusually slow laps and can also reflect traffic or car issues."
    )
    quality = directory / "quality.parquet"
    if quality.is_file():
        with st.expander("Lap filtering ledger"):
            st.dataframe(pd.read_parquet(quality), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="TyreIQ · Race Pace Lab", page_icon=":material/speed:",
                       layout="wide")
    st.html(ASSETS / "dashboard.css")
    try:
        directory = active_directory()
        report, laps, forecasts, attributions = read_run(directory)
    except FileNotFoundError:
        header(None)
        st.subheader("Load historical races")
        st.write("Collect the race catalogue and train the models to open the analysis dashboard.")
        st.html('<pre class="setup-code" aria-label="Setup commands"><code>'
                'tyreiq ingest\ntyreiq train</code></pre>')
        return
    except (ValueError, KeyError, OSError) as error:
        header(None)
        st.error(f"The selected training artifacts could not be read. {error}")
        return
    header(laps["race_id"].nunique())
    analysis, comparison, validation, methodology = st.tabs([
        "Stint analysis", "Compound comparison", "Model validation", "Methodology",
    ])
    with analysis:
        race_id = stint_view(laps, forecasts, report["coverage"])
    with comparison:
        compound_view(laps, race_id)
    with validation:
        validation_view(report, attributions)
    with methodology:
        methodology_view(report, directory)


if __name__ == "__main__":
    main()
