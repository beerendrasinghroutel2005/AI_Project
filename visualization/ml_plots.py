"""Plotly figures for ML diagnostics, model comparison and physics-vs-ML analysis."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from machine_learning.dataset_generator import UNIT_MAP
from machine_learning.preprocessing import ALGORITHM_LABELS

COLOR_MAIN = "#1f4e79"
COLOR_PRED = "#e67e22"
COLOR_ERR = "#c0392b"


def _layout(title: str, xlabel: str, ylabel: str) -> dict:
    return dict(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
        xaxis=dict(title=xlabel, gridcolor="#e6ecf2"),
        yaxis=dict(title=ylabel, gridcolor="#e6ecf2"),
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=12),
        margin=dict(l=70, r=30, t=60, b=60),
    )


def plot_actual_vs_predicted(
    y_actual: np.ndarray, y_pred: np.ndarray, target: str, algorithm_label: str
) -> go.Figure:
    """Scatter of actual simulator target versus ML prediction with ideal y=x line."""
    lo = float(min(np.min(y_actual), np.min(y_pred)))
    hi = float(max(np.max(y_actual), np.max(y_pred)))
    unit = UNIT_MAP.get(target, "-")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_actual,
            y=y_pred,
            mode="markers",
            name=f"{algorithm_label} predictions",
            marker=dict(color=COLOR_MAIN, size=6, opacity=0.65),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal agreement (y = x)",
            line=dict(color=COLOR_ERR, dash="dash", width=2),
        )
    )
    fig.update_layout(
        **_layout(
            f"Actual vs Predicted: {target} ({algorithm_label})",
            f"Physics simulator value ({unit})",
            f"ML predicted value ({unit})",
        )
    )
    fig.update_layout(legend=dict(x=0.01, y=0.99))
    return fig


def plot_residuals(
    y_pred: np.ndarray, residuals: np.ndarray, target: str, algorithm_label: str
) -> go.Figure:
    """Residual plot (actual - predicted) against predicted value."""
    unit = UNIT_MAP.get(target, "-")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(color=COLOR_MAIN, size=6, opacity=0.65),
        )
    )
    fig.add_hline(y=0.0, line_color=COLOR_ERR, line_dash="dash", line_width=2)
    fig.update_layout(
        **_layout(
            f"Residual Analysis: {target} ({algorithm_label})",
            f"Predicted value ({unit})",
            f"Residual = actual - predicted ({unit})",
        )
    )
    return fig


def plot_error_distribution(residuals: np.ndarray, target: str, algorithm_label: str) -> go.Figure:
    """Histogram of prediction residuals."""
    unit = UNIT_MAP.get(target, "-")
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=40,
            name="Residual count",
            marker_color=COLOR_MAIN,
            opacity=0.8,
        )
    )
    fig.update_layout(
        **_layout(
            f"Prediction Error Distribution: {target} ({algorithm_label})",
            f"Residual = actual - predicted ({unit})",
            "Count (-)",
        )
    )
    return fig


def plot_model_comparison(summary: pd.DataFrame, target: str, metric: str = "test_rmse") -> go.Figure:
    """Bar chart comparing algorithms for a target on a chosen metric."""
    grp = summary[summary["target"] == target].copy()
    labels = grp["algorithm_label"].tolist()
    values = grp[metric].tolist()
    unit = UNIT_MAP.get(target, "-")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[COLOR_MAIN if a != "gradient_boosting" else COLOR_PRED for a in grp["algorithm"]],
            text=[f"{v:.5g}" for v in values],
            textposition="outside",
            name=metric,
        )
    )
    fig.update_layout(
        **_layout(
            f"Algorithm Comparison - {metric}: {target}",
            "Regression algorithm",
            f"{metric} ({unit}, lower is better for MAE/MSE/RMSE; higher for R2)",
        )
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_cv_comparison(summary: pd.DataFrame, target: str) -> go.Figure:
    """3-fold cross-validation RMSE with +/- 1 std error bars."""
    grp = summary[summary["target"] == target].copy()
    unit = UNIT_MAP.get(target, "-")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=grp["algorithm_label"],
            y=grp["cv_rmse_mean"],
            error_y=dict(type="data", array=grp["cv_rmse_std"], visible=True),
            marker_color=COLOR_MAIN,
            name="CV RMSE (mean +/- std)",
        )
    )
    fig.update_layout(
        **_layout(
            f"3-Fold Cross-Validation RMSE: {target}",
            "Regression algorithm",
            f"CV RMSE ({unit}, lower is better)",
        )
    )
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, target: str, algorithm_label: str) -> go.Figure:
    """Horizontal bar chart of tree-based feature importance."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=importance_df["importance"],
            y=importance_df["feature"],
            orientation="h",
            marker_color=COLOR_MAIN,
            name="Feature importance",
        )
    )
    fig.update_layout(
        **_layout(
            f"Feature Importance: {target} ({algorithm_label})",
            "Relative importance (-)",
            "Input feature",
        )
    )
    return fig


def plot_physics_vs_ml_bar(physics_value: float, ml_value: float, target: str) -> go.Figure:
    """Side-by-side bar chart of physics and ML values for one test case."""
    unit = UNIT_MAP.get(target, "-")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Physics (first principles)", "ML prediction"],
            y=[physics_value, ml_value],
            marker_color=[COLOR_MAIN, COLOR_PRED],
            text=[f"{physics_value:.6g}", f"{ml_value:.6g}"],
            textposition="outside",
        )
    )
    fig.update_layout(
        **_layout(
            f"Physics vs ML Prediction: {target}",
            "Method",
            f"{target} ({unit})",
        )
    )
    fig.update_layout(showlegend=False)
    return fig
