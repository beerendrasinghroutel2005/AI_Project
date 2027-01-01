"""Preprocessing helpers and sklearn estimator definitions (leakage-free pipelines)."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config.settings import FEATURE_COLUMNS, RANDOM_SEED, TEST_SIZE, TARGET_COLUMNS

ALGORITHM_NAMES = [
    "linear_regression",
    "ridge_regression",
    "random_forest",
    "gradient_boosting",
    "support_vector_regression",
]

ALGORITHM_LABELS: Dict[str, str] = {
    "linear_regression": "Linear Regression",
    "ridge_regression": "Ridge Regression",
    "random_forest": "Random Forest Regressor",
    "gradient_boosting": "Gradient Boosting Regressor",
    "support_vector_regression": "Support Vector Regression",
}

# Scaling is required for Ridge (regularization) and SVR (RBF kernel distance).
SCALED_ALGORITHMS = {"ridge_regression", "support_vector_regression"}

# Candidate hyperparameters for GridSearchCV (kept modest for reproducibility and runtime).
PARAM_GRIDS: Dict[str, dict] = {
    "linear_regression": {},
    "ridge_regression": {"estimator__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]},
    "random_forest": {
        "estimator__n_estimators": [100, 200],
        "estimator__max_depth": [None, 12],
        "estimator__min_samples_leaf": [1, 3],
    },
    "gradient_boosting": {
        "estimator__n_estimators": [100, 200],
        "estimator__learning_rate": [0.05, 0.1],
        "estimator__max_depth": [2, 3],
    },
    "support_vector_regression": {
        "estimator__C": [10.0, 100.0],
        "estimator__epsilon": [0.001, 0.01],
        "estimator__gamma": ["scale"],
    },
}


def make_estimator(algorithm: str, seed: int = RANDOM_SEED):
    """Instantiate the base regressor for an algorithm key."""
    if algorithm == "linear_regression":
        return LinearRegression()
    if algorithm == "ridge_regression":
        return Ridge(max_iter=10_000, random_state=seed)
    if algorithm == "random_forest":
        return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
    if algorithm == "gradient_boosting":
        return GradientBoostingRegressor(random_state=seed)
    if algorithm == "support_vector_regression":
        return SVR(kernel="rbf")
    raise ValueError(f"Unknown algorithm: {algorithm}")


def build_pipeline(algorithm: str, seed: int = RANDOM_SEED) -> Pipeline:
    """Build a scikit-learn Pipeline; scaling is embedded and fit only on training folds."""
    steps = []
    if algorithm in SCALED_ALGORITHMS:
        steps.append(("scaler", StandardScaler()))
    steps.append(("estimator", make_estimator(algorithm, seed=seed)))
    return Pipeline(steps)


def split_dataset(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Reproducible train/test split."""
    return train_test_split(df, test_size=test_size, random_state=seed)


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Select documented physically meaningful feature columns."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    X = df[FEATURE_COLUMNS].copy()
    if X.isna().any().any() or not X.replace([float("inf"), float("-inf")], float("nan")).notna().all().all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    return X


def get_target_vector(df: pd.DataFrame, target: str) -> pd.Series:
    """Select a documented target column and verify finiteness."""
    if target not in TARGET_COLUMNS or target not in df.columns:
        raise ValueError(f"Unknown or missing target: {target}")
    y = df[target].copy()
    if y.isna().any() or not np_isfinite_series(y):
        raise ValueError(f"Target '{target}' contains NaN or infinite values.")
    return y


def np_isfinite_series(s: pd.Series) -> bool:
    import numpy as np

    return bool(np.isfinite(s.to_numpy()).all())
