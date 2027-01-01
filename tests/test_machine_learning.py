"""Automated tests for synthetic dataset, trained models and prediction validity."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from config.settings import DATASET_DOMAIN, FEATURE_COLUMNS, TARGET_COLUMNS
from machine_learning.dataset_generator import generate_dataset, load_dataset
from machine_learning.evaluate import (
    best_model_per_target,
    evaluate_model_on_test,
    get_feature_importance,
    get_test_predictions,
    load_evaluation_summary,
)
from machine_learning.predict import (
    build_feature_row,
    check_input_domain,
    compare_physics_and_ml,
    predict_target,
    validate_prediction_inputs,
)
from machine_learning.train import compute_metrics, load_model_artifact
from physics.performance import validate_supersonic_domain

VALID_INPUT = {
    "gamma": 1.4,
    "gas_constant": 287.05,
    "p0_pa": 2_000_000.0,
    "t0_k": 1200.0,
    "p_amb_pa": 60_000.0,
    "area_ratio_exit": 6.0,
    "contraction_ratio": 3.0,
}


def test_dataset_reproducibility_and_validity():
    a = generate_dataset(n_samples=40, seed=7)
    b = generate_dataset(n_samples=40, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == FEATURE_COLUMNS + TARGET_COLUMNS
    assert np.isfinite(a.to_numpy()).all()
    for _, row in a.iterrows():
        validate_supersonic_domain(row["p0_pa"], row["p_amb_pa"], row["area_ratio_exit"], row["gamma"])
        assert row["pressure_ratio_p0_pa"] == pytest.approx(row["p0_pa"] / row["p_amb_pa"])
        assert row["exit_mach"] > 1.0
        assert 0 < row["exit_pressure_ratio"] < 1.0


def test_saved_dataset_exists_and_is_finite():
    df = load_dataset()
    assert len(df) >= 100
    assert np.isfinite(df.to_numpy()).all()


def test_evaluation_summary_complete():
    summary = load_evaluation_summary()
    assert len(summary) == 4 * 5
    for target in TARGET_COLUMNS:
        grp = summary[summary["target"] == target]
        assert set(grp["algorithm"]) == {
            "linear_regression",
            "ridge_regression",
            "random_forest",
            "gradient_boosting",
            "support_vector_regression",
        }
        assert (grp["test_r2"] > -1.0).all()
        assert (grp["test_rmse"] >= 0).all()
        assert (grp["cv_rmse_mean"] >= 0).all()


@pytest.mark.parametrize("target", TARGET_COLUMNS)
@pytest.mark.parametrize(
    "algorithm",
    ["linear_regression", "ridge_regression", "random_forest", "gradient_boosting", "support_vector_regression"],
)
def test_model_loading_and_prediction_finite(target, algorithm):
    artifact = load_model_artifact(target, algorithm)
    assert isinstance(artifact["pipeline"], Pipeline)
    X = build_feature_row(VALID_INPUT)
    pred = artifact["pipeline"].predict(X)
    assert pred.shape == (1,)
    assert math.isfinite(float(pred[0]))


def test_metrics_and_recomputed_test_metrics_consistent():
    artifact = load_model_artifact("exit_mach", "gradient_boosting")
    y_actual, y_pred, residuals = get_test_predictions("exit_mach", "gradient_boosting")
    assert len(y_actual) == len(y_pred) == len(residuals)
    assert np.allclose(residuals, y_actual - y_pred)
    recomputed = evaluate_model_on_test("exit_mach", "gradient_boosting")
    for k in ("mae", "mse", "rmse", "r2"):
        assert recomputed[k] == pytest.approx(artifact["test_metrics"][k], rel=1e-9)
    assert compute_metrics(y_actual, y_pred)["rmse"] >= 0


def test_predict_target_and_domain_warnings():
    res = predict_target(VALID_INPUT, "thrust_coefficient", "gradient_boosting")
    assert res["in_domain"] is True
    assert res["warnings"] == []
    assert math.isfinite(float(res["prediction"]))

    out = dict(VALID_INPUT)
    out["p0_pa"] = 20_000_000.0
    res_out = predict_target(out, "thrust_coefficient", "gradient_boosting")
    assert res_out["in_domain"] is False
    assert len(res_out["warnings"]) > 0
    in_bounds, warnings = check_input_domain(out)
    assert not in_bounds and any("p0_pa" in w for w in warnings)


def test_physics_ml_comparison_validity():
    comp = compare_physics_and_ml(VALID_INPUT, "exit_mach", "gradient_boosting")
    assert comp["physics_value"] > 1.0
    assert comp["ml_value"] > 1.0
    assert comp["absolute_error"] >= 0
    assert comp["percentage_error"] is not None and comp["percentage_error"] >= 0
    assert comp["absolute_error"] == pytest.approx(abs(comp["physics_value"] - comp["ml_value"]))
    assert comp["in_domain"] is True


def test_invalid_inputs_raise():
    bad = dict(VALID_INPUT)
    bad["gamma"] = 0.8
    with pytest.raises(ValueError):
        validate_prediction_inputs(bad)
    bad = dict(VALID_INPUT)
    bad["p_amb_pa"] = 1_900_000.0
    with pytest.raises(ValueError):
        validate_prediction_inputs(bad)
    bad = dict(VALID_INPUT)
    bad["p_amb_pa"] = 1_500_000.0
    with pytest.raises(ValueError):
        validate_prediction_inputs(bad)
    bad = dict(VALID_INPUT)
    bad["t0_k"] = float("nan")
    with pytest.raises(ValueError):
        validate_prediction_inputs(bad)
    with pytest.raises(ValueError):
        predict_target(VALID_INPUT, "nonexistent_target", "gradient_boosting")


def test_feature_importance_and_best_models():
    fi = get_feature_importance("exit_mach", "random_forest")
    assert fi is not None
    assert set(fi["feature"]) == set(FEATURE_COLUMNS)
    assert np.all(fi["importance"] >= 0)
    assert get_feature_importance("exit_mach", "linear_regression") is None
    best = best_model_per_target()
    assert set(best.keys()) == set(TARGET_COLUMNS)
