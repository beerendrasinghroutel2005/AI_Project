"""Page 7: Model evaluation, cross-validation and residual diagnostics."""

import streamlit as st

from config.settings import TARGET_COLUMNS
from machine_learning.dataset_generator import UNIT_MAP
from machine_learning.evaluate import (
    best_model_per_target,
    evaluate_model_on_test,
    get_feature_importance,
    get_test_predictions,
)
from machine_learning.preprocessing import ALGORITHM_LABELS, ALGORITHM_NAMES
from ui.common import apply_style, cached_summary
from visualization.ml_plots import (
    plot_actual_vs_predicted,
    plot_cv_comparison,
    plot_error_distribution,
    plot_feature_importance,
    plot_model_comparison,
    plot_residuals,
)

apply_style()
st.title("7 | Model Evaluation")
st.caption("Held-out test metrics, 3-fold cross-validation and residual diagnostics (synthetic data)")

summary = cached_summary()
best = best_model_per_target(summary)
target = st.selectbox("Evaluate target", TARGET_COLUMNS, format_func=lambda t: f"{t} ({UNIT_MAP[t]})")
grp = summary[summary["target"] == target].sort_values("test_rmse").reset_index(drop=True)

st.header("Algorithm Comparison Table")
display_cols = [
    "algorithm_label",
    "cv_rmse_mean",
    "cv_rmse_std",
    "test_mae",
    "test_mse",
    "test_rmse",
    "test_r2",
]
st.dataframe(grp[display_cols].round(6), width="stretch", hide_index=True)
st.caption(
    f"Best test RMSE for {target}: {ALGORITHM_LABELS[best[target]]} "
    f"(RMSE = {grp.loc[grp['algorithm'] == best[target], 'test_rmse'].iloc[0]:.6g} {UNIT_MAP[target]}). "
    "Linear models underperform because the governing equations are nonlinear in the chosen features."
)

metric_choice = st.selectbox(
    "Comparison metric",
    ["test_rmse", "test_mae", "test_mse", "test_r2"],
    format_func=lambda m: {
        "test_rmse": "Test RMSE (lower is better)",
        "test_mae": "Test MAE (lower is better)",
        "test_mse": "Test MSE (lower is better)",
        "test_r2": "Test R^2 (higher is better)",
    }[m],
)
st.plotly_chart(plot_model_comparison(summary, target, metric=metric_choice), width="stretch")
st.caption(f"Algorithm comparison for {target} using {metric_choice} on the held-out 20% test split.")

st.plotly_chart(plot_cv_comparison(summary, target), width="stretch")
st.caption("3-fold cross-validation RMSE on the training split only (error bars = +/- 1 standard deviation).")

st.header("Detailed Diagnostics for Selected Model")
algorithm = st.selectbox(
    "Inspect model",
    ALGORITHM_NAMES,
    index=ALGORITHM_NAMES.index(best[target]),
    format_func=lambda a: ALGORITHM_LABELS[a],
)
y_actual, y_pred, residuals = get_test_predictions(target, algorithm)
metrics = evaluate_model_on_test(target, algorithm)
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("MAE", f"{metrics['mae']:.6g}")
with m2:
    st.metric("MSE", f"{metrics['mse']:.6g}")
with m3:
    st.metric("RMSE", f"{metrics['rmse']:.6g}")
with m4:
    st.metric("R^2", f"{metrics['r2']:.5f}")

label = ALGORITHM_LABELS[algorithm]
st.plotly_chart(plot_actual_vs_predicted(y_actual, y_pred, target, label), width="stretch")
st.caption("Points on the dashed y = x line indicate exact agreement with the physics simulator.")

d1, d2 = st.columns(2)
with d1:
    st.plotly_chart(plot_residuals(y_pred, residuals, target, label), width="stretch")
    st.caption("Residuals versus predictions; systematic curvature indicates model bias.")
with d2:
    st.plotly_chart(plot_error_distribution(residuals, target, label), width="stretch")
    st.caption("Distribution of prediction errors; centered narrow distributions are desirable.")

fi = get_feature_importance(target, algorithm)
if fi is not None:
    st.plotly_chart(plot_feature_importance(fi, target, label), width="stretch")
    st.caption(
        "Impurity-based relative feature importances for the tree ensemble. Note that ideal "
        "choked targets are theoretically independent of contraction ratio (Ac/At)."
    )
else:
    st.info(f"{label} does not expose tree-based feature importances.")

st.caption(
    "Important: all metrics above measure agreement with the synthetic physics simulator on "
    "simulated data. They are not a measure of experimental rocket motor prediction accuracy."
)
