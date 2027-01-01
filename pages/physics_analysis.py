"""Page 2: First-principles physics-based nozzle analysis."""

import math

import streamlit as st

from config.settings import GasProperties, NozzleGeometry, OperatingConditions
from physics.isentropic_flow import (
    critical_density_ratio,
    critical_pressure_ratio,
    critical_temperature_ratio,
    density_ratio,
    pressure_ratio,
    stagnation_density,
    temperature_ratio,
)
from physics.performance import G0_M_S2, analyze_performance
from ui.common import apply_style, check_case_validity, render_input_form
from visualization.performance_plots import plot_performance_vs_area_ratio, plot_thrust_breakdown

apply_style()
st.title("2 | Physics-Based Analysis")
st.caption("First-principles ideal-gas isentropic C-D nozzle model (SI units)")

with st.expander("Simulation parameters and valid domain", expanded=True):
    inputs = render_input_form("physics")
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
res = analyze_performance(gas, geom, cond)
rho0 = cond.p0_pa / (gas.gas_constant * cond.t0_k)

st.header("Stagnation & Critical (Sonic Throat) Properties")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Stagnation density rho0", f"{rho0:.5f} kg/m^3")
    st.metric("Throat area A*", f"{geom.throat_area_m2:.6e} m^2")
    st.metric("Exit area Ae", f"{geom.exit_area_m2:.6e} m^2")
with c2:
    st.metric("T*/T0 (gamma-dependent)", f"{critical_temperature_ratio(gas.gamma):.6f}")
    st.metric("P*/P0 (critical ratio)", f"{critical_pressure_ratio(gas.gamma):.6f}")
    st.metric("rho*/rho0", f"{critical_density_ratio(gas.gamma):.6f}")
with c3:
    st.metric("Throat static temperature T*", f"{cond.t0_k * critical_temperature_ratio(gas.gamma):.2f} K")
    st.metric("Throat static pressure P*", f"{cond.p0_pa * critical_pressure_ratio(gas.gamma):.3e} Pa")
    st.metric("Exit expansion state", res.expansion_state.title())

st.header("Exit Thermodynamic & Flow Properties")
e1, e2, e3, e4 = st.columns(4)
with e1:
    st.metric("Exit Mach number Me", f"{res.exit_mach:.5f}")
    st.metric("Exit velocity Ve", f"{res.exit_velocity_m_s:.2f} m/s")
with e2:
    st.metric("Exit pressure Pe", f"{res.exit_pressure_pa:.4e} Pa")
    st.metric("Exit pressure ratio Pe/P0", f"{res.exit_pressure_ratio:.6f}")
with e3:
    st.metric("Exit temperature Te", f"{res.exit_temperature_k:.2f} K")
    st.metric("Exit temperature ratio Te/T0", f"{res.exit_temperature_ratio:.6f}")
with e4:
    st.metric("Exit density rho_e", f"{res.exit_density_kg_m3:.6f} kg/m^3")
    st.metric("Exit density ratio rho_e/rho0", f"{res.exit_density_ratio:.6f}")

st.header("Nozzle Performance Results")
p1, p2, p3 = st.columns(3)
with p1:
    st.metric("Choked mass flow rate mdot", f"{res.mass_flow_rate_kg_s:.5f} kg/s")
    st.metric("Momentum thrust", f"{res.momentum_thrust_n:.2f} N")
with p2:
    st.metric("Pressure thrust", f"{res.pressure_thrust_n:.2f} N")
    st.metric("Total thrust F", f"{res.total_thrust_n:.2f} N")
with p3:
    st.metric("Effective exhaust velocity c_eff", f"{res.effective_exhaust_velocity_m_s:.2f} m/s")
    st.metric("Specific impulse Isp", f"{res.specific_impulse_s:.3f} s")

st.metric("Thrust coefficient Cf = F/(P0*At)", f"{res.thrust_coefficient:.5f}")
st.caption(
    f"Characteristic velocity c* = P0*At/mdot = {res.characteristic_velocity_m_s:.2f} m/s; "
    f"g0 = {G0_M_S2} m/s^2; pressure thrust fraction = {res.pressure_thrust_fraction * 100:.2f}%."
)

st.header("Engineering Interpretation")
st.markdown(
    f"Because the chamber stagnation state is subsonic (M ≈ 0) and the desired exit is supersonic "
    f"(Me = {res.exit_mach:.3f}), the flow accelerates to M = 1 at the minimum-area throat. "
    f"At M = 1 the critical ratios are T*/T0 = {critical_temperature_ratio(gas.gamma):.4f}, "
    f"P*/P0 = {critical_pressure_ratio(gas.gamma):.4f} and rho*/rho0 = "
    f"{critical_density_ratio(gas.gamma):.4f} for gamma = {gas.gamma:.3f}. "
    f"Downstream of the throat the area-Mach relation has two branches; the diverging section "
    f"follows the supersonic branch, so Mach increases while static P, T and rho decrease. "
    f"Choked mass flow is set solely by P0, T0, A*, gamma and R; increasing Ae/At cannot raise mdot."
)

st.plotly_chart(plot_thrust_breakdown(res), width="stretch")
st.caption(
    "Momentum thrust mdot*Ve and pressure thrust (Pe - Pa)*Ae. A negative pressure thrust "
    "indicates an overexpanded nozzle; a positive value indicates underexpansion."
)

st.plotly_chart(plot_performance_vs_area_ratio(gas, geom, cond), width="stretch")
st.caption(
    "Idealized Cf and Isp versus exit area ratio for the current chamber conditions and gas. "
    "Curves reflect only physically valid choked, fully-supersonic cases."
)
