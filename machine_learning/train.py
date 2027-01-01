"""Training of five regression algorithms for four idealized nozzle targets.

Every model is trained inside a leakage-free scikit-learn Pipeline with
3-fold cross-validation hyperparameter tuning on the training split only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score

from config.settings import (
    DATASET_DOMAIN,
    FEATURE_COLUMNS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TARGET_COLUMNS,
    TEST_SIZE,
)
from machine_learning.dataset_generator import (
    FEATURE_DESCRIPTIONS,
    TARGET_DESCRIPTIONS,
    UNIT_MAP,
    load_dataset,
)
from machine_learning.preprocessing import (
    ALGORITHM_LABELS,
    ALGORITHM_NAMES,
    PARAM_GRIDS,
    build_pipeline,
    get_feature_matrix,
    get_target_vector,
    split_dataset,
)

CV_FOLDS = 3


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE and R^2."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def model_path(target: str, algorithm: str) -> Path:
    """Canonical path for a saved model artifact."""
    return MODELS_DIR / f"{target}__{algorithm}.joblib"


def train_single_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target: str,
    algorithm: str,
    seed: int = RANDOM_SEED,
) -> dict:
    """Tune, fit, evaluate and return one model artifact dictionary."""
    pipeline = build_pipeline(algorithm, seed=seed)
    grid = PARAM_GRIDS.get(algorithm, {})
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)

    if grid:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_
        cv_rmse_mean = float(-search.best_score_)
        cv_rmse_std = float(search.cv_results_["std_test_score"][search.best_index_])
        best_params = dict(search.best_params_)
    else:
        best_pipeline = pipeline.fit(X_train, y_train)
        cv_rmse = -cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
        )
        cv_rmse_mean = float(cv_rmse.mean())
        cv_rmse_std = float(cv_rmse.std())
        best_params = {}

    y_pred_train = best_pipeline.predict(X_train)
    y_pred_test = best_pipeline.predict(X_test)
    test_metrics = compute_metrics(y_test.to_numpy(), y_pred_test)
    train_metrics = compute_metrics(y_train.to_numpy(), y_pred_train)

    artifact = {
        "pipeline": best_pipeline,
        "target": target,
        "algorithm": algorithm,
        "algorithm_label": ALGORITHM_LABELS[algorithm],
        "features": FEATURE_COLUMNS,
        "units": UNIT_MAP[target],
        "seed": seed,
        "cv_folds": CV_FOLDS,
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "best_params": best_params,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
    return artifact


def save_model_artifact(artifact: dict, path: Path | None = None) -> Path:
    """Persist a trained model artifact with joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = path or model_path(artifact["target"], artifact["algorithm"])
    joblib.dump(artifact, path)
    return path


def load_model_artifact(target: str, algorithm: str) -> dict:
    """Load a trained model artifact; raises FileNotFoundError if absent."""
    path = model_path(target, algorithm)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run train_all_models() first."
        )
    return joblib.load(path)


def train_all_models(
    df: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
) -> pd.DataFrame:
    """Train all target/algorithm combinations and persist evaluation results."""
    if df is None:
        df = load_dataset()
    train_df, test_df = split_dataset(df, test_size=test_size, seed=seed)

    X_train = get_feature_matrix(train_df)
    X_test = get_feature_matrix(test_df)
    summary_rows: List[dict] = []

    for target in TARGET_COLUMNS:
        y_train = get_target_vector(train_df, target)
        y_test = get_target_vector(test_df, target)
        for algorithm in ALGORITHM_NAMES:
            artifact = train_single_model(
                X_train, y_train, X_test, y_test, target, algorithm, seed=seed
            )
            save_model_artifact(artifact)
            row = {
                "target": target,
                "target_units": UNIT_MAP[target],
                "algorithm": algorithm,
                "algorithm_label": ALGORITHM_LABELS[algorithm],
                "cv_rmse_mean": artifact["cv_rmse_mean"],
                "cv_rmse_std": artifact["cv_rmse_std"],
                "train_mae": artifact["train_metrics"]["mae"],
                "train_rmse": artifact["train_metrics"]["rmse"],
                "train_r2": artifact["train_metrics"]["r2"],
                "test_mae": artifact["test_metrics"]["mae"],
                "test_mse": artifact["test_metrics"]["mse"],
                "test_rmse": artifact["test_metrics"]["rmse"],
                "test_r2": artifact["test_metrics"]["r2"],
                "best_params": json.dumps(artifact["best_params"], default=str),
            }
            summary_rows.append(row)
            print(
                f"[{target}][{algorithm}] CV RMSE={row['cv_rmse_mean']:.6g} | "
                f"Test RMSE={row['test_rmse']:.6g} | Test R2={row['test_r2']:.5f}"
            )

    summary = pd.DataFrame(summary_rows)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(PROCESSED_DATA_DIR / "model_evaluation.csv", index=False)

    meta = {
        "random_seed": seed,
        "test_size": test_size,
        "n_samples": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "cv_folds": CV_FOLDS,
        "features": FEATURE_COLUMNS,
        "targets": TARGET_COLUMNS,
        "units": UNIT_MAP,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "target_descriptions": TARGET_DESCRIPTIONS,
        "domain": DATASET_DOMAIN,
        "synthetic_data_notice": "Metrics reflect agreement with the physics simulator on synthetic data, not experimental accuracy.",
    }
    (MODELS_DIR / "training_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = train_all_models()
    print("\nTraining complete.")
    print(summary[["target", "algorithm_label", "test_rmse", "test_r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
