"""Evaluate baselines and ML models on the strictly future test snapshot."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_EVAL_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SNAPSHOT,
    VAL_SNAPSHOT,
    ensure_directories,
)
from src.train_model import compute_recency_baseline_scores, score_predictions


def evaluate_all_models(
    dataset: pd.DataFrame,
    training_artifacts: dict[str, Any],
    split_summary: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all trained models + baselines on test split and save evidence artifacts."""
    ensure_directories()

    test_df = dataset[dataset["split"] == "test"].copy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["repeat_purchase"].to_numpy()

    fitted_models = training_artifacts["fitted_models"]
    best_model_name = training_artifacts["best_model_name"]
    best_model = training_artifacts["best_model"]
    optimal_threshold = training_artifacts["optimal_threshold"]
    val_table = training_artifacts["val_metrics"]

    test_rows: list[dict[str, Any]] = []

    # Heuristic recency baseline on test
    recency_test_proba = compute_recency_baseline_scores(test_df)
    test_rows.append(
        {
            "model": "RecencyRuleBaseline",
            "split": "test",
            **score_predictions(y_test, recency_test_proba, threshold=0.50),
        }
    )

    for name, model in fitted_models.items():
        proba = model.predict_proba(X_test)[:, 1]
        test_rows.append(
            {
                "model": name,
                "split": "test",
                **score_predictions(y_test, proba, threshold=0.50),
            }
        )
        if name == best_model_name and optimal_threshold != 0.50:
            test_rows.append(
                {
                    "model": f"{name} (Val-Tuned Threshold)",
                    "split": "test",
                    **score_predictions(y_test, proba, threshold=optimal_threshold),
                }
            )

    test_table = pd.DataFrame(test_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    comparison_df = pd.concat([val_table, test_table], ignore_index=True)
    comparison_df.to_csv(MODEL_EVAL_DIR / "model_comparison.csv", index=False)

    # Detailed evaluation for best model
    best_proba = best_model.predict_proba(X_test)[:, 1]
    best_pred_default = (best_proba >= 0.50).astype(int)
    best_pred_tuned = (best_proba >= optimal_threshold).astype(int)

    cm_default = confusion_matrix(y_test, best_pred_default).tolist()
    cm_tuned = confusion_matrix(y_test, best_pred_tuned).tolist()

    # Threshold trade-off curve
    thresh_rows = []
    for t in np.arange(0.15, 0.86, 0.05):
        m = score_predictions(y_test, best_proba, threshold=float(t))
        p = (best_proba >= t).astype(int)
        m["predicted_positive_count"] = int(p.sum())
        m["predicted_positive_pct"] = round(float(p.mean()), 4)
        thresh_rows.append(m)
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(MODEL_EVAL_DIR / "threshold_tradeoffs.csv", index=False)

    # Permutation importance on holdout test set (associations, not causality)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean": np.round(perm.importances_mean, 5),
            "importance_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("importance_mean", ascending=False)
    imp_df.to_csv(MODEL_EVAL_DIR / "feature_importance.csv", index=False)

    # Also save standardized Logistic Regression coefficients for interpretability
    if "LogisticRegression" in fitted_models:
        lr_pipe = fitted_models["LogisticRegression"]
        coefs = lr_pipe.named_steps["classifier"].coef_[0]
        # Note: ColumnTransformer outputs SKEWED_POSITIVE_FEATURES first, then remainder features
        prep_names = list(lr_pipe.named_steps["log_prep"].get_feature_names_out())
        lr_df = pd.DataFrame(
            {"feature": prep_names, "std_coefficient": np.round(coefs, 4)}
        ).sort_values("std_coefficient", ascending=False)
        lr_df.to_csv(MODEL_EVAL_DIR / "logistic_coefficients.csv", index=False)

    # Save figures
    _save_evaluation_figures(y_test, best_proba, best_pred_tuned, optimal_threshold, best_model_name, imp_df)

    # Persist evaluation summary & model metadata
    test_metrics_default = score_predictions(y_test, best_proba, threshold=0.50)
    test_metrics_tuned = score_predictions(y_test, best_proba, threshold=optimal_threshold)

    summary = {
        "best_model": best_model_name,
        "validation_snapshot": VAL_SNAPSHOT,
        "test_snapshot": TEST_SNAPSHOT,
        "optimal_threshold_from_validation": optimal_threshold,
        "test_metrics_at_0_50": test_metrics_default,
        "test_metrics_at_tuned_threshold": test_metrics_tuned,
        "confusion_matrix_at_0_50": cm_default,
        "confusion_matrix_at_tuned_threshold": cm_tuned,
        "split_summary": split_summary,
    }
    with open(MODEL_EVAL_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def _save_evaluation_figures(
    y_test: np.ndarray,
    proba: np.ndarray,
    pred: np.ndarray,
    threshold: float,
    model_name: str,
    imp_df: pd.DataFrame,
) -> None:
    """Generate ROC, PR, confusion matrix, and permutation importance PNGs."""
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    RocCurveDisplay.from_predictions(y_test, proba, ax=axes[0], name=model_name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Holdout ROC Curve")

    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=axes[1], name=model_name)
    axes[1].set_title("Holdout Precision-Recall Curve")

    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[2])
    axes[2].set_title(f"Confusion Matrix (t={threshold:.2f})")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_evaluation_overview.png", dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    top_imp = imp_df.sort_values("importance_mean", ascending=True)
    ax2.barh(top_imp["feature"], top_imp["importance_mean"], color="#2563eb")
    ax2.set_title(f"Permutation Feature Importance ({model_name} - Holdout ROC-AUC Drop)")
    ax2.set_xlabel("Mean ROC-AUC Decrease")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig2)
