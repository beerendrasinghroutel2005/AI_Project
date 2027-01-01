"""Shared Streamlit UI components and cached data access."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from config.settings import DATASET_DOMAIN, DEFAULT_GAMMA, DEFAULT_GAS_CONSTANT, DEFAULT_P0_PA, DEFAULT_P_AMB_PA, DEFAULT_T0_K, DEFAULT_AREA_RATIO_EXIT, DEFAULT_CONTRACTION_RATIO
from machine_learning.dataset_generator import load_dataset
from machine_learning.evaluate import load_evaluation_summary
from machine_learning.predict import validate_prediction_inputs

DEFAULT_INPUTS: Dict[str, float] = {
    "gamma": DEFAULT_GAMMA,
    "gas_constant": DEFAULT_GAS_CONSTANT,
    "p0_pa": DEFAULT_P0_PA,
    "t0_k": DEFAULT_T0_K,
    "p_amb_pa": DEFAULT_P_AMB_PA,
    "area_ratio_exit": DEFAULT_AREA_RATIO_EXIT,
    "contraction_ratio": DEFAULT_CONTRACTION_RATIO,
}

INPUT_LABELS: Dict[str, str] = {
    "gamma": "Ratio of specific heats, gamma (-)",
    "gas_constant": "Specific gas constant, R (J/(kg*K))",
    "p0_pa": "Chamber stagnation pressure, P0 (Pa)",
    "t0_k": "Chamber stagnation temperature, T0 (K)",
    "p_amb_pa": "Ambient pressure, Pa (Pa)",
    "area_ratio_exit": "Exit area ratio, Ae/At (-)",
    "contraction_ratio": "Contraction ratio, Ac/At (-)",
}

INPUT_HELPS: Dict[str, str] = {
    "gamma": "Calorically perfect gas assumption; 1.4 for air-like ideal gas.",
    "gas_constant": "Ideal-gas constant R; speed of sound a = sqrt(gamma*R*T).",
    "p0_pa": "Chamber total pressure; thrust scales linearly with P0.",
    "t0_k": "Chamber total temperature; sets ideal exhaust velocity scale.",
    "p_amb_pa": "External back pressure; determines pressure-thrust contribution.",
    "area_ratio_exit": "Fixes supersonic exit Mach through the area-Mach relation.",
    "contraction_ratio": "Inlet-to-throat area ratio; ideal choked targets are insensitive to it.",
}


def apply_style() -> None:
    """Apply restrained, professional typography and layout settings."""
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1180px;}
        .stMetric {background-color: #f4f7fb; border: 1px solid #dde5ef; border-radius: 6px; padding: 10px 12px;}
        h1 {color: #1f4e79; font-weight: 700;}
        h2 {color: #1f4e79; border-bottom: 1px solid #dde5ef; padding-bottom: 0.35rem;}
        h3 {color: #2c5f8a;}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_dataset():
    return load_dataset()


@st.cache_data(show_spinner=False)
def cached_summary():
    return load_evaluation_summary()


def render_input_form(key_prefix: str = "inputs") -> Dict[str, float]:
    """Render validated engineering input controls; return parameter dictionary."""
    cols = st.columns(2)
    values: Dict[str, float] = {}
    keys = list(DATASET_DOMAIN.keys())
    for idx, key in enumerate(keys):
        low, high = DATASET_DOMAIN[key]
        ui_low, ui_high = _ui_bounds(key, low, high)
        with cols[idx % 2]:
            step = (high - low) / 100.0
            help_text = f"{INPUT_HELPS[key]} Training domain: [{low:.6g}, {high:.6g}]."
            values[key] = float(
                st.number_input(
                    INPUT_LABELS[key],
                    min_value=float(ui_low),
                    max_value=float(ui_high),
                    value=float(DEFAULT_INPUTS[key]),
                    step=step,
                    format="%.5g",
                    help=help_text,
                    key=f"{key_prefix}_{key}",
                )
            )
    return values


def _ui_bounds(key: str, low: float, high: float) -> Tuple[float, float]:
    """Permit controlled out-of-domain entry so extrapolation warnings are visible."""
    if key == "gamma":
        return (1.05, 2.0)
    return (max(1.0, 0.5 * low), 2.0 * high)


def check_case_validity(inputs: Dict[str, float]) -> bool:
    """Validate physical consistency; display a clear error if invalid."""
    try:
        validate_prediction_inputs(inputs)
    except ValueError as exc:
        st.error(f"Invalid operating case: {exc}")
        return False
    return True
