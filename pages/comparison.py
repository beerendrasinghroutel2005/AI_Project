"""Page 5: Direct physics versus machine learning comparison."""

import streamlit as st

from config.settings import TARGET_COLUMNS
from machine_learning.dataset_generator import TARGET_DESCRIPTIONS
from machine_learning.predict import compare_physics_and_ml
from machine_learning.preprocessing import ALGORITHM_LABELS, ALGORITHM_NAMES
from ui.common import apply_style, check_case_validity, render_input_form
from visualization.ml_plots import plot_physics_vs_ml_bar

apply_style()
st.title("5 | Physics vs ML Comparison")
st.caption("First-principles analytical result versus saved ML regression prediction for identical inputs")

c1, c2 = st.columns(2)
with c1:
    target = st.selectbox(
        "Comparison target",
        TARGET_COLUMNS,
        format_func=lambda t: f"{t}",
    )
with c2:
    algorithm = st.selectbox(
        "ML model",
        ALGORITHM_NAMES,
        format_func=lambda a: ALGORITHM_LABELS[a],
    )

with st.expander("Operating case", expanded=True):
    inputs = render_input_form("comparison")
    valid = check_case_validity(inputs)

if not valid:
    st.stop()

comp = compare_physics_and_ml(inputs, target, algorithm)
unit = comp["units"]

st.header("Side-by-Side Results")
v1, v2, v3, v4 = st.columns(4)
with v1:
    st.metric("Physics (first principles)", f"{comp['physics_value']:.6g}", help=f"Units: {unit}")
with v2:
    st.metric(f"ML ({comp['algorithm_label']})", f"{comp['ml_value']:.6g}", help=f"Units: {unit}")
with v3:
    st.metric("Absolute error", f"{comp['absolute_error']:.6g}", help=f"Units: {unit}")
with v4:
    pct = comp["percentage_error"]
    st.metric("Percentage error", "N/A (physics ~ 0)" if pct is None else f"{pct:.4f} %")

st.plotly_chart(plot_physics_vs_ml_bar(comp["physics_value"], comp["ml_value"], target), width="stretch")
st.caption(
    f"Direct comparison of {target} ({unit}) for the specified operating point. "
    "The physics value is an exact solution of the idealized governing equations; the ML value "
    "is an approximation learned from simulated examples."
)

if not comp["in_domain"]:
    st.warning("Case is outside the training domain; discrepancies are expected to grow.")
    for w in comp["warnings"]:
        st.markdown(f"- {w}")

st.header("Discrepancy Discussion")
st.markdown(
    f"{TARGET_DESCRIPTIONS[target]} Discrepancies arise from three sources: (1) approximation "
    "bias of the regression hypothesis (linear models underfit the inherently nonlinear "
    "area-Mach and pressure-ratio relations), (2) finite training coverage of the 7-dimensional "
    "parameter domain, and (3) interpolation error of tree kernels or RBF kernels between "
    "sampled points. The physics result carries no statistical error within the stated ideal-gas, "
    "isentropic, choked-flow assumptions. The held-out test RMSE for this model is "
    f"{comp['test_metrics']['rmse']:.6g} {unit} (R^2 = {comp['test_metrics']['r2']:.5f}), "
    "which sets the expected scale of ML deviation on unseen simulated cases."
)
