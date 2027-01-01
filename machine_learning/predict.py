"""Model inference, domain validation, and physics-vs-ML comparison."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    DATASET_DOMAIN,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    GasProperties,
    NozzleGeometry,
    OperatingConditions,
)
from machine_learning.dataset_generator import UNIT_MAP
from machine_learning.train import load_model_artifact
from physics.performance import analyze_performance, validate_supersonic_domain


def check_input_domain(inputs: Dict[str, float]) -> Tuple[bool, List[str]]:
    """Return (in_bounds, warnings) relative to the documented training domain."""
    warnings: List[str] = []
    for key, (low, high) in DATASET_DOMAIN.items():
        val = inputs.get(key)
        if val is None or not np.isfinite(val):
            warnings.append(f"{key} is missing or non-finite.")
            continue
        if val < low or val > high:
            warnings.append(f"{key}={val:.6g} lies outside training domain [{low:.6g}, {high:.6g}].")
    return (len(warnings) == 0), warnings


def validate_prediction_inputs(inputs: Dict[str, float]) -> None:
    """Raise ValueError for physically invalid or non-finite prediction inputs."""
    for key in DATASET_DOMAIN:
        if key not in inputs:
            raise ValueError(f"Missing required input: {key}")
        val = float(inputs[key])
        if not np.isfinite(val):
            raise ValueError(f"Non-finite input for {key}.")
    gas = GasProperties(gamma=float(inputs["gamma"]), gas_constant=float(inputs["gas_constant"]))
    cond = OperatingConditions(
        p0_pa=float(inputs["p0_pa"]),
        t0_k=float(inputs["t0_k"]),
        p_amb_pa=float(inputs["p_amb_pa"]),
    )
    geom = NozzleGeometry(
        contraction_ratio=float(inputs["contraction_ratio"]),
        exit_area_ratio=float(inputs["area_ratio_exit"]),
    )
    gas.validate()
    geom.validate()
    cond.validate()
    validate_supersonic_domain(
        cond.p0_pa, cond.p_amb_pa, float(inputs["area_ratio_exit"]), gas.gamma
    )


def build_feature_row(inputs: Dict[str, float]) -> pd.DataFrame:
    """Assemble a single-row DataFrame with documented features."""
    row = {key: float(inputs[key]) for key in DATASET_DOMAIN}
    row["pressure_ratio_p0_pa"] = row["p0_pa"] / row["p_amb_pa"]
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_target(
    inputs: Dict[str, float], target: str, algorithm: str, check_domain_bounds: bool = True
) -> Dict[str, object]:
    """Predict one target using a saved model with domain diagnostics."""
    if target not in TARGET_COLUMNS:
        raise ValueError(f"Unknown target: {target}")
    validate_prediction_inputs(inputs)
    in_bounds, warnings = check_input_domain(inputs)
    if not in_bounds and not check_domain_bounds:
        warnings = []
    artifact = load_model_artifact(target, algorithm)
    X = build_feature_row(inputs)
    pred = float(artifact["pipeline"].predict(X)[0])
    return {
        "prediction": pred,
        "units": UNIT_MAP[target],
        "target": target,
        "algorithm": algorithm,
        "algorithm_label": artifact["algorithm_label"],
        "in_domain": in_bounds,
        "warnings": warnings,
        "test_metrics": artifact["test_metrics"],
        "cv_rmse_mean": artifact["cv_rmse_mean"],
    }


def compare_physics_and_ml(
    inputs: Dict[str, float], target: str, algorithm: str
) -> Dict[str, object]:
    """Compute first-principles physics result and ML prediction for the same case."""
    gas = GasProperties(gamma=float(inputs["gamma"]), gas_constant=float(inputs["gas_constant"]))
    geom = NozzleGeometry(
        contraction_ratio=float(inputs["contraction_ratio"]),
        exit_area_ratio=float(inputs["area_ratio_exit"]),
    )
    cond = OperatingConditions(
        p0_pa=float(inputs["p0_pa"]),
        t0_k=float(inputs["t0_k"]),
        p_amb_pa=float(inputs["p_amb_pa"]),
    )
    physics = analyze_performance(gas, geom, cond)
    physics_value = float(getattr(physics, target))
    ml = predict_target(inputs, target, algorithm)
    pred_value = float(ml["prediction"])
    abs_error = abs(pred_value - physics_value)
    pct_error = (abs_error / abs(physics_value) * 100.0) if abs(physics_value) > 1e-12 else None
    return {
        "target": target,
        "units": UNIT_MAP[target],
        "physics_value": physics_value,
        "ml_value": pred_value,
        "absolute_error": abs_error,
        "percentage_error": pct_error,
        "algorithm_label": ml["algorithm_label"],
        "in_domain": ml["in_domain"],
        "warnings": ml["warnings"],
        "performance": physics,
        "test_metrics": ml["test_metrics"],
    }
