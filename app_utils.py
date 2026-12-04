"""Shared data loaders, model loader, and scoring helpers for the Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    DATA_QUALITY_DIR,
    FEATURE_COLUMNS,
    MODEL_EVAL_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORT_DATA_DIR,
)


@st.cache_resource(ttl=3600)
def load_model_bundle():
    """Load trained sklearn model pipeline and metadata."""
    model = joblib.load(MODELS_DIR / "repeat_purchase_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


@st.cache_data(ttl=3600, max_entries=2)
def load_transactions() -> pd.DataFrame:
    """Load cleaned transactions parquet for fast in-app aggregation."""
    df = pd.read_parquet(PROCESSED_DATA_DIR / "cleaned_transactions.parquet")
    return df


@st.cache_data(ttl=3600, max_entries=2)
def load_customers() -> pd.DataFrame:
    """Load customer dimension with lifetime KPIs and RFM segments."""
    return pd.read_csv(REPORT_DATA_DIR / "dim_customers.csv")


@st.cache_data(ttl=3600, max_entries=2)
def load_predictions() -> pd.DataFrame:
    """Load holdout test predictions export."""
    return pd.read_csv(REPORT_DATA_DIR / "predictions.csv")


@st.cache_data(ttl=3600, max_entries=2)
def load_snapshots() -> pd.DataFrame:
    """Load full customer snapshot features and labels for evaluation/lookup."""
    return pd.read_parquet(PROCESSED_DATA_DIR / "customer_snapshots.parquet")


@st.cache_data(ttl=3600, max_entries=2)
def load_evaluation_artifacts() -> dict:
    """Load data quality logs and model evaluation tables."""
    with open(DATA_QUALITY_DIR / "data_quality_log.json", "r", encoding="utf-8") as f:
        dq_log = json.load(f)
    dq_summary = pd.read_csv(DATA_QUALITY_DIR / "data_quality_summary.csv")
    model_comp = pd.read_csv(MODEL_EVAL_DIR / "model_comparison.csv")
    thresh_df = pd.read_csv(MODEL_EVAL_DIR / "threshold_tradeoffs.csv")
    feat_imp = pd.read_csv(MODEL_EVAL_DIR / "feature_importance.csv")
    lr_coefs = pd.read_csv(MODEL_EVAL_DIR / "logistic_coefficients.csv")
    eval_outcomes = pd.read_csv(REPORT_DATA_DIR / "evaluation_outcomes.csv")
    dim_snapshots = pd.read_csv(REPORT_DATA_DIR / "dim_snapshots.csv")
    return {
        "dq_log": dq_log,
        "dq_summary": dq_summary,
        "model_comparison": model_comp,
        "threshold_tradeoffs": thresh_df,
        "feature_importance": feat_imp,
        "logistic_coefficients": lr_coefs,
        "evaluation_outcomes": eval_outcomes,
        "dim_snapshots": dim_snapshots,
    }


def score_feature_frame(features_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Score a DataFrame containing FEATURE_COLUMNS using the saved ML model."""
    model, _ = load_model_bundle()
    X = features_df[FEATURE_COLUMNS].copy()
    probs = model.predict_proba(X)[:, 1]
    out = features_df.copy()
    out["repeat_purchase_probability"] = np.round(probs, 4)
    out["predicted_label"] = (probs >= threshold).astype(int)
    out["score_band"] = np.where(
        out["repeat_purchase_probability"] >= 0.70,
        "High (>=0.70)",
        np.where(out["repeat_purchase_probability"] >= 0.40, "Medium (0.40-0.69)", "Low (<0.40)"),
    )
    return out


def recommend_action(prob: float) -> tuple[str, str, str]:
    """Return (band_label, color, outreach_recommendation) for a predicted probability."""
    if prob >= 0.70:
        return (
            "High (>=0.70)",
            "green",
            "High repeat propensity: prioritize VIP loyalty perks, early access, or cross-sell bundles rather than deep discounts.",
        )
    if prob >= 0.40:
        return (
            "Medium (0.40-0.69)",
            "orange",
            "Persuadable mid-tier: target with personalized product reminders or modest basket incentives.",
        )
    return (
        "Low (<0.40)",
        "red",
        "Low repeat propensity: avoid costly manual outreach; enroll in automated win-back campaigns or low-cost email flows.",
    )
