"""Plotly charts with consistent timing and compound encodings."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from tyreiq.features import COMPOUNDS

GREEN = "#d4ed8e"
MINT = "#82cdb7"
TEXT = "#c0cdc1"
COMPOUND_COLORS = dict(zip(COMPOUNDS, ["#fa968c", "#eacc75", "#d3e3eb"], strict=True))
COMPOUND_STYLES = dict(zip(COMPOUNDS, ["solid", "dash", "dot"], strict=True))
LABELS = {
    "tyre_age": "Tyre age", "stint_lap": "Laps on current stint", "stint": "Stint number",
    "remaining_km": "Distance to finish", "length_km": "Circuit length",
    "track_temp": "Track temperature", "air_temp": "Air temperature",
    "crossing_gap": "Crossing gap", "compound": "Compound", "driver": "Driver",
    "team": "Team", "circuit": "Circuit",
}


def style(figure: go.Figure, x: str, y: str, height: int = 342) -> go.Figure:
    figure.update_layout(
        height=height, autosize=True, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT, "size": 12, "family": "Arial, sans-serif"},
        margin={"l": 52, "r": 12, "t": 34, "b": 47},
        legend={"orientation": "h", "x": 0, "y": 1.03, "yanchor": "bottom", "font_size": 10},
        hoverlabel={"bgcolor": "#202a24", "bordercolor": "#465247"},
        xaxis={"title": x, "gridcolor": "#2c3830", "zeroline": False},
        yaxis={"title": y, "gridcolor": "#2c3830", "zerolinecolor": "#3c4940"},
    )
    return figure


def lap_pace(
    stint: pd.DataFrame, projection: pd.DataFrame, origin: int, show_interval: bool,
) -> go.Figure:
    figure = go.Figure()
    if show_interval and not projection.empty:
        with_interval = projection.dropna(subset=["lower", "upper"])
        if not with_interval.empty:
            figure.add_trace(go.Scatter(
                x=with_interval["lap_number"], y=with_interval["upper"], mode="lines",
                line={"width": 0}, hoverinfo="skip", showlegend=False,
            ))
            figure.add_trace(go.Scatter(
                x=with_interval["lap_number"], y=with_interval["lower"], mode="lines",
                line={"width": 0}, fill="tonexty", fillcolor="rgba(212,237,142,0.17)",
                hoverinfo="skip", name="90% target band",
            ))
    actual = stint.set_index("lap_number")
    actual = actual.reindex(range(int(actual.index.min()), int(actual.index.max()) + 1))
    figure.add_trace(go.Scatter(
        x=actual.index, y=actual["lap_seconds"], name="Observed", mode="lines+markers",
        marker={"size": 5, "color": MINT}, line={"color": MINT, "width": 2},
        hovertemplate="Race lap %{x}<br>%{y:.3f} s<extra>Observed</extra>",
    ))
    figure.add_trace(go.Scatter(
        x=actual.index, y=actual["prediction"], name="Lap-start estimate", mode="lines",
        line={"color": "#a8b9a8", "dash": "dot", "width": 1.7},
        hovertemplate="Race lap %{x}<br>%{y:.3f} s<extra>Lap-start estimate</extra>",
    ))
    if not projection.empty:
        figure.add_trace(go.Scatter(
            x=projection["lap_number"], y=projection["prediction"], name="Forecast",
            mode="lines+markers", marker={"size": 5},
            line={"color": GREEN, "dash": "dash", "width": 2.5},
            hovertemplate="Race lap %{x}<br>%{y:.3f} s<extra>Forecast</extra>",
        ))
        figure.add_vline(x=origin, line_width=1, line_dash="dot", line_color="#8d9c88")
    flags = stint.loc[stint["dropoff"]]
    if not flags.empty:
        figure.add_trace(go.Scatter(
            x=flags["lap_number"], y=flags["lap_seconds"], name="Pace drop-off",
            mode="markers", marker={"symbol": "diamond", "color": "#fa968c", "size": 9},
            hovertemplate="Race lap %{x}<extra>Pace drop-off</extra>",
        ))
    return style(figure, "Race lap", "Lap time · seconds")


def compounds(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for compound in COMPOUNDS:
        sample = frame.loc[frame["compound"].eq(compound)]
        if sample.empty:
            continue
        figure.add_trace(go.Scatter(
            x=sample["tyre_age"], y=sample["median_delta"], customdata=sample[["laps", "stints"]],
            mode="lines+markers", name=compound.title(),
            marker={"size": 5, "color": COMPOUND_COLORS[compound]},
            line={"color": COMPOUND_COLORS[compound], "dash": COMPOUND_STYLES[compound]},
            hovertemplate=("Age %{x:.0f} laps<br>Median %{y:+.2f} s<br>"
                           "%{customdata[0]} laps across %{customdata[1]} stints<extra></extra>"),
        ))
    return style(figure, "Tyre age · laps", "Observed pace change · seconds", height=378)


def age_curve(frame: pd.DataFrame, limit: float) -> go.Figure:
    figure = go.Figure(go.Scatter(
        x=frame["tyre_age"], y=frame["age_delta"], mode="lines+markers",
        marker={"size": 4}, line={"color": GREEN, "width": 2},
        hovertemplate="Age %{x:.0f} laps<br>%{y:+.2f} s<extra></extra>",
    ))
    figure.add_hline(y=limit, line_dash="dot", line_width=1, line_color="#aab7a7")
    figure = style(figure, "Tyre age · laps", "Change · s", height=150)
    figure.update_layout(margin={"l": 40, "r": 10, "t": 7, "b": 37}, showlegend=False)
    return figure


def shap_bars(ranking: pd.Series) -> go.Figure:
    figure = go.Figure(go.Bar(
        x=ranking.to_numpy(), y=[LABELS[key] for key in ranking.index],
        orientation="h", marker_color=MINT, hovertemplate="%{x:.3f} s<extra></extra>",
    ))
    figure = style(figure, "Mean absolute SHAP contribution · seconds", "", height=350)
    figure.update_layout(margin_l=120, margin_t=6)
    return figure
