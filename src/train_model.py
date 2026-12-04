"""Train baseline and ML classification models on time-ordered snapshots."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import (
    FEATURE_COLUMNS,
    HISTORY_DAYS,
    MODELS_DIR,
    RANDOM_STATE,
    SKEWED_POSITIVE_FEATURES,
    ensure_directories,
)


def compute_recency_baseline_scores(df: pd.DataFrame) -> np.ndarray:
    """Return heuristic probability-like score inversely proportional to recency_days."""
    return 1.0 - np.clip(df["recency_days"].to_numpy(dtype=float) / float(HISTORY_DAYS), 0.0, 1.0)


def build_candidate_models() -> dict[str, Any]:
    """Instantiate candidate sklearn pipelines and estimators with fixed seed."""
    log_prep = ColumnTransformer(
        transformers=[
            (
                "log1p",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ]
                ),
                SKEWED_POSITIVE_FEATURES,
            ),
        ],
        remainder=SimpleImputer(strategy="median"),
        verbose_feature_names_out=False,
    )

    return {
        "MajorityBaseline": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": Pipeline(
            steps=[
                ("log_prep", log_prep),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=10,
                        class_weight="balanced_subsample",
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=4,
            max_iter=250,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def score_predictions(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.50) -> dict[str, float]:
    """Compute classification metrics at a given probability threshold."""
    pred = (proba >= threshold).astype(int)
    return {
        "positive_prevalence": round(float(np.mean(y_true)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "threshold": round(float(threshold), 2),
    }


def find_best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Select probability threshold maximizing F1 on the validation split."""
    best_t = 0.50
    best_f1 = -1.0
    for t in np.arange(0.20, 0.81, 0.02):
        pred = (proba >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 2)


def train_and_select_models(dataset: pd.DataFrame) -> dict[str, Any]:
    """Fit all baselines & models on train split only, select best on validation."""
    ensure_directories()

    train_df = dataset[dataset["split"] == "train"].copy()
    val_df = dataset[dataset["split"] == "validation"].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["repeat_purchase"].to_numpy()
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["repeat_purchase"].to_numpy()

    candidates = build_candidate_models()
    fitted_models: dict[str, Any] = {}
    val_rows: list[dict[str, Any]] = []

    # 1. Heuristic recency baseline (no fitting needed)
    recency_val_proba = compute_recency_baseline_scores(val_df)
    recency_metrics = score_predictions(y_val, recency_val_proba, threshold=0.50)
    val_rows.append({"model": "RecencyRuleBaseline", "split": "validation", **recency_metrics})

    # 2. Fit sklearn baselines & ML models strictly on train_df
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        fitted_models[name] = estimator
        if hasattr(estimator, "predict_proba"):
            val_proba = estimator.predict_proba(X_val)[:, 1]
        else:
            val_proba = estimator.predict(X_val).astype(float)
        metrics = score_predictions(y_val, val_proba, threshold=0.50)
        val_rows.append({"model": name, "split": "validation", **metrics})

    val_table = pd.DataFrame(val_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)

    # Select best ML model (excluding baselines) by validation ROC-AUC
    ml_only = val_table[~val_table["model"].isin(["MajorityBaseline", "RecencyRuleBaseline"])]
    best_model_name = str(ml_only.iloc[0]["model"])
    best_model = fitted_models[best_model_name]

    # Tune threshold on validation split (never on test)
    best_val_proba = best_model.predict_proba(X_val)[:, 1]
    optimal_threshold = find_best_f1_threshold(y_val, best_val_proba)

    # Save best model & feature list
    joblib.dump(best_model, MODELS_DIR / "repeat_purchase_model.joblib")
    with open(MODELS_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)

    return {
        "fitted_models": fitted_models,
        "val_metrics": val_table,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "optimal_threshold": optimal_threshold,
    }
