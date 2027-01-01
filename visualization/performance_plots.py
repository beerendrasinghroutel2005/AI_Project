"""Engineering performance figures derived directly from the physics engine."""

from __future__ import annotations

import plotly.graph_objects as go

from config.settings import GasProperties, NozzleGeometry, OperatingConditions
from physics.performance import NozzlePerformance, analyze_performance


def plot_performance_vs_area_ratio(
    gas: GasProperties,
    geometry: NozzleGeometry,
    conditions: OperatingConditions,
    ar_min: float = 1.5,
    ar_max: float = 12.0,
    n_points: int = 60,
) -> go.Figure:
    """Show idealized Cf and Isp versus nozzle exit area ratio Ae/At."""
    import numpy as np

    ars = np.linspace(ar_min, ar_max, n_points)
    cf, isp = [], []
    for ar in ars:
        geom = NozzleGeometry(
            throat_radius_m=geometry.throat_radius_m,
            contraction_ratio=geometry.contraction_ratio,
            exit_area_ratio=float(ar),
        )
        try:
            res = analyze_performance(gas, geom, conditions)
        except ValueError:
            cf.append(float("nan"))
            isp.append(float("nan"))
        else:
            cf.append(res.thrust_coefficient)
            isp.append(res.specific_impulse_s)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ars, y=cf, mode="lines", name="Thrust coefficient Cf (-)", line=dict(color="#1f4e79", width=3)))
    fig.add_trace(
        go.Scatter(
            x=ars,
            y=isp,
            mode="lines",
            name="Specific impulse Isp (s)",
            line=dict(color="#c0392b", width=3),
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=dict(text="Idealized Nozzle Performance vs Exit Area Ratio", x=0.5, xanchor="center", font=dict(size=16)),
        xaxis=dict(title="Exit-to-throat area ratio Ae/At (-)", gridcolor="#e6ecf2"),
        yaxis=dict(title="Thrust coefficient Cf (-)", gridcolor="#e6ecf2"),
        yaxis2=dict(title="Specific impulse Isp (s)", overlaying="y", side="right"),
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        hovermode="x unified",
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=70, r=70, t=60, b=60),
    )
    return fig


def plot_thrust_breakdown(performance: NozzlePerformance) -> go.Figure:
    """Bar chart of momentum thrust and pressure thrust contributions."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Momentum thrust", "Pressure thrust"],
            y=[performance.momentum_thrust_n, performance.pressure_thrust_n],
            marker_color=["#1f4e79", "#e67e22"],
            text=[f"{performance.momentum_thrust_n:.1f} N", f"{performance.pressure_thrust_n:.1f} N"],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="Thrust Components (Idealized)", x=0.5, xanchor="center", font=dict(size=16)),
        xaxis=dict(title="Thrust component"),
        yaxis=dict(title="Force (N)", gridcolor="#e6ecf2"),
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        margin=dict(l=70, r=30, t=60, b=60),
        showlegend=False,
    )
    return fig
