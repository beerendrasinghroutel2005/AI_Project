"""Page 4: Trained ML model prediction and domain diagnostics."""

import pandas as pd
import streamlit as st

from config.settings import DATASET_DOMAIN, FEATURE_COLUMNS, TARGET_COLUMNS
from machine_learning.dataset_generator import TARGET_DESCRIPTIONS, UNIT_MAP
from machine_learning.predict import predict_target
from machine_learning.preprocessing import ALGORITHM_LABELS, ALGORITHM_NAMES
from ui.common import apply_style, check_case_validity, render_input_form

apply_style()
st.title("4 | Machine Learning Prediction")
st.caption("Predict selected nozzle performance targets using trained regression pipelines")

c1, c2 = st.columns(2)
with c1:
    target = st.selectbox(
        "Prediction target",
        TARGET_COLUMNS,
        format_func=lambda t: f"{t} ({UNIT_MAP[t]})",
    )
with c2:
    algorithm = st.selectbox(
        "Trained ML model",
        ALGORITHM_NAMES,
        format_func=lambda a: ALGORITHM_LABELS[a],
    )

st.markdown(f"**Target definition:** {TARGET_DESCRIPTIONS[target]}")

with st.expander("Prediction inputs (same SI units as simulation)", expanded=True):
    inputs = render_input_form("ml")
    valid = check_case_validity(inputs)

if not valid:
    st.stop()

result = predict_target(inputs, target, algorithm)
m = result["test_metrics"]

st.header("Prediction Result")
st.metric(
    f"Predicted {target}",
    f"{result['prediction']:.6g}",
    help=f"Units: {result['units']}",
)
st.caption(f"Model: {result['algorithm_label']} | Target units: {result['units']}")
st.caption(
    "This ML output is a data-driven approximation of the physics simulator, not a "
    "first-principles calculation and not an experimental measurement."
)

if result["in_domain"]:
    st.success("Input lies inside the documented training domain and is choked fully-supersonic.")
else:
    st.warning("Out-of-domain input: prediction is an extrapolation and may be unreliable.")
    for w in result["warnings"]:
        st.markdown(f"- {w}")

st.header("Model Evaluation on Held-Out Synthetic Test Set")
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric("MAE", f"{m['mae']:.6g}")
with m2:
    st.metric("MSE", f"{m['mse']:.6g}")
with m3:
    st.metric("RMSE", f"{m['rmse']:.6g}")
with m4:
    st.metric("R^2", f"{m['r2']:.5f}")
with m5:
    st.metric("3-fold CV RMSE", f"{result['cv_rmse_mean']:.6g}")
st.caption(
    "These metrics quantify agreement with the synthetic physics simulator on the 20% "
    "held-out test split; they do not represent experimental prediction accuracy."
)

st.header("Training Domain (Physically Valid Simulation Envelope)")
domain_rows = [
    {
        "Parameter": k,
        "Minimum": lo,
        "Maximum": hi,
        "Current input": inputs[k],
        "In range": lo <= inputs[k] <= hi,
    }
    for k, (lo, hi) in DATASET_DOMAIN.items()
]
st.dataframe(pd.DataFrame(domain_rows), width="stretch", hide_index=True)
with st.expander("Model input feature vector"):
    from machine_learning.predict import build_feature_row

    st.dataframe(build_feature_row(inputs), width="stretch", hide_index=True)
    st.caption(f"Features used by all models: {', '.join(FEATURE_COLUMNS)}")
