"""Page 6: Synthetic dataset exploration."""

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import DATASET_DOMAIN, FEATURE_COLUMNS, TARGET_COLUMNS
from machine_learning.dataset_generator import FEATURE_DESCRIPTIONS, TARGET_DESCRIPTIONS, UNIT_MAP
from ui.common import apply_style, cached_dataset

apply_style()
st.title("6 | Dataset Explorer")
st.warning(
    "Synthetic educational dataset generated from the ideal nozzle physics simulator. "
    "These are simulated values, not experimental measurements."
)

df = cached_dataset()

st.header("Dataset Preview")
st.dataframe(df.head(20), width="stretch")
st.caption(
    f"{len(df)} physically valid choked, fully-supersonic rows; "
    f"{len(FEATURE_COLUMNS)} input features and {len(TARGET_COLUMNS)} target quantities."
)

st.header("Descriptive Statistics")
st.dataframe(df.describe().T.round(5), width="stretch")

st.header("Correlation Matrix (Pearson)")
corr = df.corr()
fig_corr = px.imshow(
    corr,
    text_auto=".2f",
    color_continuous_scale="RdBu",
    zmin=-1,
    zmax=1,
    title="Pearson Correlation of Features and Targets",
    labels=dict(color="Correlation (-)"),
)
fig_corr.update_layout(template="plotly_white", font=dict(family="Arial, sans-serif", size=11))
st.plotly_chart(fig_corr, width="stretch")
st.caption(
    "Linear correlation highlights monotonic relationships; nonlinear dependencies "
    "(such as Ae/At -> exit Mach and P0/Pa -> Cf) are also present and motivate nonlinear regressors."
)

st.header("Feature Distributions")
for col in FEATURE_COLUMNS:
    if col in DATASET_DOMAIN:
        low, high = DATASET_DOMAIN[col]
        domain_note = f"Training domain: [{low:.6g}, {high:.6g}]."
    else:
        domain_note = "Derived dimensionless feature P0/Pa from the sampled P0 and Pa ranges."
    fig = px.histogram(
        df,
        x=col,
        nbins=40,
        title=f"Distribution of {col} ({UNIT_MAP[col]})",
        labels={col: f"{col} ({UNIT_MAP[col]})"},
        color_discrete_sequence=["#1f4e79"],
    )
    fig.update_layout(template="plotly_white", font=dict(family="Arial, sans-serif", size=11))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{FEATURE_DESCRIPTIONS[col]} {domain_note}")

st.header("Target Distributions")
for col in TARGET_COLUMNS:
    fig = px.histogram(
        df,
        x=col,
        nbins=40,
        title=f"Distribution of {col} ({UNIT_MAP[col]})",
        labels={col: f"{col} ({UNIT_MAP[col]})"},
        color_discrete_sequence=["#c0392b"],
    )
    fig.update_layout(template="plotly_white", font=dict(family="Arial, sans-serif", size=11))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{TARGET_DESCRIPTIONS[col]}")
