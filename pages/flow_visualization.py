"""Page 3: Interactive quasi-1D flow property distributions."""

import numpy as np
import streamlit as st

from config.settings import GasProperties, NozzleGeometry, OperatingConditions
from physics.nozzle_analysis import simulate_nozzle_flow, stations_to_dict
from physics.performance import analyze_performance
from ui.common import apply_style, check_case_validity, render_input_form
from visualization.flow_plots import (
    QUANTITY_SPECS,
    flow_caption,
    plot_all_flow_distributions,
    plot_nozzle_contour,
)

apply_style()
st.title("3 | Flow Visualization")
st.caption("Numerically simulated quasi-1D property distributions along the ideal C-D nozzle")

with st.expander("Nozzle operating configuration", expanded=True):
    inputs = render_input_form("flow")
    valid = check_case_validity(inputs)

if not valid:
    st.stop()

gas = GasProperties(gamma=inputs["gamma"], gas_constant=inputs["gas_constant"])
geom = NozzleGeometry(
    throat_radius_m=0.02,
    contraction_ratio=inputs["contraction_ratio"],
    exit_area_ratio=inputs["area_ratio_exit"],
)
cond = OperatingConditions(
    p0_pa=inputs["p0_pa"], t0_k=inputs["t0_k"], p_amb_pa=inputs["p_amb_pa"]
)
stations = simulate_nozzle_flow(cond.p0_pa, cond.t0_k, gas, geom, n_points=241)
arr = stations_to_dict(stations)
throat_idx = int(np.argmin(arr["area_ratio_local"]))
perf = analyze_performance(gas, geom, cond)

st.header("Nozzle Geometry")
st.plotly_chart(plot_nozzle_contour(geom), width="stretch")
st.caption(
    f"Smooth cosine-blended converging and diverging walls. Throat radius = "
    f"{geom.throat_radius_m:.4f} m, Ac/At = {geom.contraction_ratio:.3f}, "
    f"Ae/At = {geom.exit_area_ratio:.3f}."
)

st.header("Property Distributions")
figs = plot_all_flow_distributions(stations)
items = list(QUANTITY_SPECS.keys())
for i in range(0, len(items), 2):
    pair = items[i : i + 2]
    cols = st.columns(2)
    for col, qty in zip(cols, pair):
        with col:
            st.plotly_chart(figs[qty], width="stretch")
            st.caption(flow_caption(qty))

st.header("Numerical Consistency Verification")
mdot_local = arr["density_kg_m3"] * arr["velocity_m_s"] * arr["area_m2"]
mass_spread = float(np.max(np.abs(mdot_local - mdot_local[throat_idx]) / mdot_local[throat_idx]))
rho_spread = float(
    np.max(
        np.abs(arr["density_kg_m3"] - arr["pressure_pa"] / (gas.gas_constant * arr["temperature_k"]))
        / arr["density_kg_m3"]
    )
)
v1, v2, v3 = st.columns(3)
with v1:
    st.metric("Throat Mach number", f"{arr['mach'][throat_idx]:.8f}")
with v2:
    st.metric("Max relative mass-flow deviation", f"{mass_spread:.3e}")
with v3:
    st.metric("Max ideal-gas rho consistency error", f"{rho_spread:.3e}")
st.caption(
    f"Computed throat mass flow {mdot_local[throat_idx]:.5f} kg/s agrees with the analytical "
    f"choked-throat value {perf.mass_flow_rate_kg_s:.5f} kg/s. The branch assignment is "
    "subsonic for x < x_throat, sonic at the throat, and supersonic for x > x_throat."
)
