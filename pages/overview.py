"""Page 1: Project overview, objectives, scope and methodology."""

import streamlit as st

from ui.common import apply_style

apply_style()

st.title("Solid Rocket Motor Nozzle Performance Analysis & Prediction")
st.caption(
    "Undergraduate Aerospace Engineering research application | Idealized quasi-1D compressible flow "
    "and supervised machine learning | SI units throughout"
)

st.header("Abstract")
st.write(
    "This application studies the performance of an idealized solid rocket motor "
    "convergent-divergent (C-D) nozzle using two independent methods: (A) first-principles "
    "compressible-flow analysis based on isentropic relations for a calorically perfect gas, and "
    "(B) supervised machine-learning regression models trained on a reproducible synthetic dataset "
    "generated exclusively from that physics engine. The system computes Mach number, static "
    "pressure, temperature, density, velocity, mass flow rate, momentum and pressure thrust, "
    "effective exhaust velocity, specific impulse and thrust coefficient. Five regression algorithms "
    "are trained and evaluated on held-out data with cross-validation, then compared directly "
    "against the analytical physics solution."
)

st.header("Problem Statement")
st.write(
    "The thrust and specific impulse of a rocket nozzle depend nonlinearly on chamber stagnation "
    "pressure and temperature, gas thermodynamic properties, ambient back pressure and nozzle "
    "geometry. Accurate first-principles evaluation requires solving the nonlinear area-Mach "
    "relation on the correct subsonic or supersonic branch and enforcing choked-flow validity. "
    "This project asks whether data-driven regressors trained on physically valid simulated cases "
    "can reproduce key nozzle performance quantities, and quantifies where linear and nonlinear "
    "models succeed or fail relative to first-principles theory."
)

st.header("Objectives")
for item in [
    "Implement and validate the isentropic flow relations, critical ratios and area-Mach solver.",
    "Simulate quasi-1D flow along a smooth converging-throat-diverging nozzle geometry.",
    "Compute ideal nozzle performance metrics with consistent SI units and explicit validity checks.",
    "Generate a reproducible, physically valid synthetic dataset from the physics engine.",
    "Train and compare Linear Regression, Ridge, Random Forest, Gradient Boosting and SVR.",
    "Evaluate generalization using a held-out test split and 3-fold cross-validation.",
    "Compare ML predictions and first-principles results honestly with error quantification.",
]:
    st.markdown(f"- {item}")

st.header("Scope of Work")
st.write(
    "The study is limited to steady, quasi-1D, inviscid, adiabatic, isentropic flow of a single "
    "calorically perfect ideal gas through a choked C-D nozzle with fully supersonic flow in the "
    "divergent section (no internal normal shock, no boundary layers, no combustion chemistry, "
    "no two-phase flow and no heat transfer). It is an educational simulation and prediction "
    "framework, not a motor design or propellant optimization tool."
)

st.header("Methodology")
st.markdown(
    "1. **Physics engine** — Isentropic relations and a bracketing `brentq` area-Mach solver select "
    "the subsonic branch upstream of the throat, M = 1 at the throat, and the supersonic branch "
    "downstream. Performance follows Sutton & Biblarz and Anderson.\n"
    "2. **Numerical validation** — Automated tests verify stagnation and sonic limits, critical "
    "ratios, area-Mach benchmarks, mass conservation and thermodynamic consistency.\n"
    "3. **Synthetic dataset** — Latin-style uniform sampling with fixed seed over a documented "
    "valid parameter domain; every candidate is checked with a normal-shock exit criterion.\n"
    "4. **Machine learning** — Leakage-free `Pipeline` objects with embedded scaling where needed, "
    "3-fold cross-validation hyperparameter tuning, and evaluation on an untouched 20% test split.\n"
    "5. **Comparison** — Predictions are compared against physics for identical inputs; ML "
    "accuracy measures agreement with the simulator on synthetic data, not experimental accuracy."
)

st.header("Technology Stack")
tech = st.columns(5)
for col, name, desc in zip(
    tech,
    ["NumPy / SciPy", "Pandas", "Matplotlib / Plotly", "Scikit-learn / Joblib", "Streamlit / Pytest"],
    [
        "Numerical arrays, root finding (brentq)",
        "Dataset storage, statistics, CSV I/O",
        "Interactive scientific figures",
        "Pipelines, tuning, model persistence",
        "Dashboard, automated validation",
    ],
):
    with col:
        st.markdown(f"**{name}**")
        st.caption(desc)

st.info(
    "All data shown in this application are simulated from the idealized physics model. "
    "No experimental motor test data or propellant formulations are used."
)
