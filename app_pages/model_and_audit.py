"""Model evaluation, threshold trade-offs, and data quality audit page."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from app_utils import load_evaluation_artifacts, load_model_bundle

_, metadata = load_model_bundle()
artifacts = load_evaluation_artifacts()

dq_log = artifacts["dq_log"]
dq_summary = artifacts["dq_summary"]
model_comp = artifacts["model_comparison"]
feat_imp = artifacts["feature_importance"]
lr_coefs = artifacts["logistic_coefficients"]
eval_outcomes = artifacts["evaluation_outcomes"]
dim_snapshots = artifacts["dim_snapshots"]

test_outcomes = eval_outcomes[eval_outcomes["split"] == "test"].copy()
y_true = test_outcomes["actual_repeat_purchase"].to_numpy()
y_prob = test_outcomes["repeat_purchase_probability"].to_numpy()

with st.container(border=True):
    st.subheader("Holdout threshold & outreach simulator", icon=":material/tune:")
    st.caption(
        f"Evaluated strictly on future holdout snapshot **{metadata['test_snapshot']}** "
        "(90-day outcome window 2011-09-09 to 2011-12-08, n = 2,779 customers, prevalence = 61.5%)."
    )
    sim_t = st.slider(
        "Evaluation threshold",
        min_value=0.15,
        max_value=0.85,
        value=float(metadata["optimal_threshold_from_validation"]),
        step=0.02,
    )
    y_pred = (y_prob >= sim_t).astype(int)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    flagged = int(y_pred.sum())
    cm = confusion_matrix(y_true, y_pred)

    with st.container(horizontal=True):
        st.metric("Holdout ROC-AUC", f"{metadata['test_metrics_at_0_50']['roc_auc']:.4f}", border=True)
        st.metric("Holdout PR-AUC", f"{metadata['test_metrics_at_0_50']['pr_auc']:.4f}", border=True)
        st.metric("Precision", f"{prec:.3f}", border=True)
        st.metric("Recall", f"{rec:.3f}", border=True)
        st.metric("F1 score", f"{f1:.3f}", border=True)
        st.metric("Customers targeted", f"{flagged:,}", f"{flagged/len(y_true)*100:.1f}% of cohort", border=True)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual: No repeat (0)", "Actual: Repeat (1)"],
        columns=["Predicted: No repeat (0)", "Predicted: Repeat (1)"],
    )
    st.markdown("**Holdout confusion matrix**")
    st.dataframe(cm_df, width="stretch")

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("Model & baseline comparison")
        split_choice = st.segmented_control(
            "Evaluation split",
            options=["test", "validation"],
            default="test",
            label_visibility="collapsed",
        )
        comp_view = model_comp[model_comp["split"] == (split_choice or "test")].copy()
        st.dataframe(
            comp_view[["model", "roc_auc", "pr_auc", "precision", "recall", "f1", "threshold"]],
            width="stretch",
            hide_index=True,
        )

with col2:
    with st.container(border=True):
        st.subheader("Feature importance (holdout ROC-AUC drop)")
        st.caption("Associations only — not causal claims.")
        imp_chart = (
            alt.Chart(feat_imp.head(12))
            .mark_bar(color="#0969da")
            .encode(
                x=alt.X("importance_mean:Q", title="Mean ROC-AUC decrease"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=[
                    alt.Tooltip("feature:N"),
                    alt.Tooltip("importance_mean:Q", format=".4f"),
                    alt.Tooltip("importance_std:Q", format=".4f"),
                ],
            )
            .properties(height=310)
        )
        st.altair_chart(imp_chart, width="stretch")

with st.container(border=True):
    st.subheader("Temporal snapshot windows & data quality audit")
    t1, t2 = st.tabs(["Temporal snapshots", "Data quality reconciliation"])
    with t1:
        st.dataframe(dim_snapshots, width="stretch", hide_index=True)
        st.caption(
            f"Customer overlap — Train∩Val: {metadata['split_summary']['customer_overlap']['train_and_validation']:,} | "
            f"Train∩Test: {metadata['split_summary']['customer_overlap']['train_and_test']:,} | "
            f"Val∩Test: {metadata['split_summary']['customer_overlap']['validation_and_test']:,}. "
            "No test label period overlaps any training or validation features or labels."
        )
    with t2:
        st.dataframe(
            dq_summary,
            width="stretch",
            hide_index=True,
            column_config={"Revenue_GBP": st.column_config.NumberColumn("Revenue (£)", format="£%.2f")},
        )
        st.caption(
            f"Net Sales = Gross Sales (£{dq_log['gross_sales_gbp']:,.2f}) + Returns (£{dq_log['returns_value_gbp']:,.2f}) = "
            f"£{dq_log['net_sales_gbp']:,.2f}."
        )
