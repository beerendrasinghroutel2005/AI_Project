"""Evaluation utilities: test predictions, metrics, residuals and feature importance."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import PROCESSED_DATA_DIR, RANDOM_SEED, TEST_SIZE
from machine_learning.dataset_generator import load_dataset
from machine_learning.preprocessing import get_feature_matrix, get_target_vector, split_dataset
from machine_learning.train import compute_metrics, load_model_artifact


def load_evaluation_summary() -> pd.DataFrame:
    """Load the persisted model comparison table."""
    path = PROCESSED_DATA_DIR / "model_evaluation.csv"
    if not path.exists():
        raise FileNotFoundError(f"Evaluation summary not found at {path}. Run train_all_models() first.")
    return pd.read_csv(path)


def get_test_predictions(
    target: str, algorithm: str, seed: int = RANDOM_SEED, test_size: float = TEST_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_actual, y_predicted, residuals) on the held-out test split."""
    df = load_dataset()
    _, test_df = split_dataset(df, test_size=test_size, seed=seed)
    X_test = get_feature_matrix(test_df)
    y_actual = get_target_vector(test_df, target).to_numpy()
    artifact = load_model_artifact(target, algorithm)
    y_pred = np.asarray(artifact["pipeline"].predict(X_test), dtype=float)
    return y_actual, y_pred, y_actual - y_pred


def evaluate_model_on_test(
    target: str, algorithm: str, seed: int = RANDOM_SEED, test_size: float = TEST_SIZE
) -> Dict[str, float]:
    """Recompute test metrics from the saved model artifact."""
    y_actual, y_pred, _ = get_test_predictions(target, algorithm, seed=seed, test_size=test_size)
    return compute_metrics(y_actual, y_pred)


def best_model_per_target(summary: pd.DataFrame | None = None) -> Dict[str, str]:
    """Return the algorithm key with lowest test RMSE for each target."""
    summary = load_evaluation_summary() if summary is None else summary
    best = {}
    for target, grp in summary.groupby("target"):
        row = grp.loc[grp["test_rmse"].idxmin()]
        best[target] = str(row["algorithm"])
    return best


def get_feature_importance(target: str, algorithm: str) -> Optional[pd.DataFrame]:
    """Return feature importances if the fitted estimator supports them."""
    artifact = load_model_artifact(target, algorithm)
    estimator = artifact["pipeline"].named_steps["estimator"]
    if not hasattr(estimator, "feature_importances_"):
        return None
    return pd.DataFrame(
        {
            "feature": artifact["features"],
            "importance": np.asarray(estimator.feature_importances_, dtype=float),
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
