"""Interactive Plotly figures for quasi-1D nozzle flow property distributions."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import plotly.graph_objects as go

from config.settings import NozzleGeometry
from physics.nozzle_analysis import NozzleStation, radius_profile, stations_to_dict

COLOR_LINE = "#1f4e79"
COLOR_ACCENT = "#c0392b"
COLOR_FILL = "rgba(31, 78, 121, 0.12)"

QUANTITY_SPECS: Dict[str, Dict[str, str]] = {
    "mach": {
        "title": "Mach Number Distribution Along Nozzle Axis",
        "ylabel": "Mach number M (-)",
        "caption": "Subsonic acceleration in the convergent section, M = 1 at the sonic throat, supersonic acceleration in the divergent section.",
    },
    "pressure_pa": {
        "title": "Static Pressure Distribution Along Nozzle Axis",
        "ylabel": "Static pressure P (Pa)",
        "caption": "Static pressure falls monotonically from chamber stagnation pressure through the throat and supersonic diverging section.",
    },
    "temperature_k": {
        "title": "Static Temperature Distribution Along Nozzle Axis",
        "ylabel": "Static temperature T (K)",
        "caption": "Internal energy converts to kinetic energy isentropically; T/T0 = 1/(1 + (gamma-1)/2 * M^2).",
    },
    "density_kg_m3": {
        "title": "Static Density Distribution Along Nozzle Axis",
        "ylabel": "Static density rho (kg/m^3)",
        "caption": "Density decreases with expansion according to rho/rho0 = (T/T0)^(1/(gamma-1)).",
    },
    "velocity_m_s": {
        "title": "Flow Velocity Distribution Along Nozzle Axis",
        "ylabel": "Flow velocity V (m/s)",
        "caption": "Velocity increases continuously from subsonic inlet to supersonic exit; V = M * sqrt(gamma * R * T).",
    },
    "area_ratio_local": {
        "title": "Normalized Nozzle Area Distribution (A/A*)",
        "ylabel": "Area ratio A/A* (-)",
        "caption": "Area minimum A/A* = 1 defines the sonic throat; the exit value A/A* = Ae/At fixes the supersonic exit Mach number.",
    },
}


def _base_layout(title: str, ylabel: str) -> dict:
    return dict(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
        xaxis=dict(title="Normalized axial position x/L (-)", gridcolor="#e6ecf2", zeroline=False),
        yaxis=dict(title=ylabel, gridcolor="#e6ecf2"),
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        hovermode="x unified",
        margin=dict(l=70, r=30, t=60, b=60),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.85)"),
    )


def plot_flow_distribution(stations: List[NozzleStation], quantity: str) -> go.Figure:
    """Return a Plotly figure for one flow quantity versus normalized axial position."""
    if quantity not in QUANTITY_SPECS:
        raise ValueError(f"Unknown flow quantity: {quantity}")
    spec = QUANTITY_SPECS[quantity]
    arr = stations_to_dict(stations)
    x = arr["x_norm"]
    y = arr[quantity]
    throat_idx = int(np.argmin(arr["area_ratio_local"]))
    x_throat = float(x[throat_idx])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=spec["ylabel"],
            line=dict(color=COLOR_LINE, width=3),
            fill="tozeroy",
            fillcolor=COLOR_FILL,
        )
    )
    fig.add_vline(
        x=x_throat,
        line_dash="dash",
        line_color=COLOR_ACCENT,
        annotation_text=f"Throat (M=1, x/L={x_throat:.3f})",
        annotation_position="top right",
    )
    fig.update_layout(**_base_layout(spec["title"], spec["ylabel"]))
    return fig


def flow_caption(quantity: str) -> str:
    return QUANTITY_SPECS[quantity]["caption"]


def plot_all_flow_distributions(stations: List[NozzleStation]) -> Dict[str, go.Figure]:
    """Return all six standard flow distribution figures."""
    return {q: plot_flow_distribution(stations, q) for q in QUANTITY_SPECS}


def plot_nozzle_contour(geometry: NozzleGeometry, n_points: int = 201) -> go.Figure:
    """Symmetric 2D wall contour of the axisymmetric nozzle (upper and lower wall)."""
    x = np.linspace(0.0, 1.0, n_points)
    r = radius_profile(x, geometry)
    total_length = (
        geometry.convergent_length_factor + geometry.divergent_length_factor
    ) * geometry.throat_radius_m
    x_m = x * total_length

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_m, y=r, mode="lines", name="Upper wall", line=dict(color=COLOR_LINE, width=3)))
    fig.add_trace(go.Scatter(x=x_m, y=-r, mode="lines", name="Lower wall", line=dict(color=COLOR_LINE, width=3)))
    fig.add_trace(
        go.Scatter(x=x_m, y=np.zeros_like(x_m), mode="lines", name="Centerline", line=dict(color="#95a5a6", width=1, dash="dot"))
    )
    fig.update_layout(
        title=dict(text="Axisymmetric C-D Nozzle Wall Contour", x=0.5, xanchor="center", font=dict(size=16)),
        xaxis=dict(title="Axial position x (m)", gridcolor="#e6ecf2"),
        yaxis=dict(title="Radius r (m)", gridcolor="#e6ecf2", scaleanchor="x", scaleratio=1),
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        hovermode="x unified",
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=70, r=30, t=60, b=60),
    )
    return fig
