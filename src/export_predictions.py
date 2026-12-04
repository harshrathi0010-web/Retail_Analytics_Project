"""Export Star-Schema Power BI tables, prediction scores, and separate evaluation outcomes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    HISTORY_DAYS,
    LABEL_DAYS,
    MODEL_EVAL_DIR,
    PROCESSED_DATA_DIR,
    REPORT_DATA_DIR,
    ensure_directories,
)


def assign_score_band(prob: float) -> str:
    """Bucket predicted probability into actionable retention score bands."""
    if prob >= 0.70:
        return "High (>=0.70)"
    if prob >= 0.40:
        return "Medium (0.40-0.69)"
    return "Low (<0.40)"


def assign_rfm_segment(row: pd.Series) -> str:
    """Map R, F, M quintile scores (1-5) into standard retail customer segments."""
    if row["LifetimeOrders"] == 0:
        return "No Valid Orders"
    r, f, m = int(row["RFM_R_Score"]), int(row["RFM_F_Score"]), int(row["RFM_M_Score"])
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if f >= 3 and r >= 3:
        return "Loyal Customers"
    if r >= 4 and f <= 2:
        return "Recent Customers"
    if r == 3 and f <= 2:
        return "Promising"
    if r <= 2 and f >= 4 and m >= 4:
        return "Can't Lose Them"
    if r <= 2 and f >= 2:
        return "At Risk"
    return "Hibernating"


def build_dim_dates(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Create a continuous daily date dimension covering the dataset span."""
    min_d = cleaned_df["InvoiceDate"].min().normalize()
    max_d = cleaned_df["InvoiceDate"].max().normalize()
    dates = pd.date_range(min_d, max_d, freq="D")
    dim = pd.DataFrame({"Date": dates})
    dim["DateKey"] = dim["Date"].dt.strftime("%Y-%m-%d")
    dim["Year"] = dim["Date"].dt.year
    dim["Quarter"] = "Q" + dim["Date"].dt.quarter.astype(str)
    dim["Month"] = dim["Date"].dt.month
    dim["MonthName"] = dim["Date"].dt.strftime("%b")
    dim["YearMonth"] = dim["Date"].dt.strftime("%Y-%m")
    dim["Day"] = dim["Date"].dt.day
    dim["DayOfWeek"] = dim["Date"].dt.dayofweek + 1
    dim["DayName"] = dim["Date"].dt.strftime("%a")
    dim["IsWeekend"] = dim["Date"].dt.dayofweek >= 5
    return dim[
        [
            "DateKey",
            "Date",
            "Year",
            "Quarter",
            "Month",
            "MonthName",
            "YearMonth",
            "Day",
            "DayOfWeek",
            "DayName",
            "IsWeekend",
        ]
    ]


def build_dim_customers(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Create one row per known CustomerID with lifetime KPIs and RFM segments."""
    known = cleaned_df[cleaned_df["CustomerID"].notna()].copy()
    known["CustomerID"] = known["CustomerID"].astype("int64")

    valid = known[known["IsValidSale"]]
    returns = known[known["IsReturn"]]

    all_cids = pd.Index(sorted(known["CustomerID"].unique()), name="CustomerID")
    dim = pd.DataFrame(index=all_cids)

    # Modal country across all transactions for each customer
    dim["Country"] = known.groupby("CustomerID")["Country"].agg(lambda s: s.mode().iat[0])

    # Valid sales metrics
    v_grp = valid.groupby("CustomerID")
    dim["FirstOrderDate"] = v_grp["InvoiceDate"].min()
    dim["LastOrderDate"] = v_grp["InvoiceDate"].max()
    dim["LifetimeOrders"] = v_grp["Invoice"].nunique()
    dim["LifetimeGrossSales"] = v_grp["LineAmount"].sum()
    dim["LifetimeUnits"] = v_grp["Quantity"].sum()
    dim["UniqueProducts"] = v_grp["StockCode"].nunique()

    # Returns metrics
    r_grp = returns.groupby("CustomerID")
    dim["LifetimeReturnsValue"] = r_grp["LineAmount"].sum()
    dim["LifetimeReturnEvents"] = r_grp["Invoice"].nunique()

    dim["LifetimeOrders"] = dim["LifetimeOrders"].fillna(0).astype("int64")
    dim["LifetimeGrossSales"] = dim["LifetimeGrossSales"].fillna(0.0).round(2)
    dim["LifetimeUnits"] = dim["LifetimeUnits"].fillna(0).astype("int64")
    dim["UniqueProducts"] = dim["UniqueProducts"].fillna(0).astype("int64")
    dim["LifetimeReturnsValue"] = dim["LifetimeReturnsValue"].fillna(0.0).round(2)
    dim["LifetimeReturnEvents"] = dim["LifetimeReturnEvents"].fillna(0).astype("int64")
    dim["LifetimeNetSales"] = (dim["LifetimeGrossSales"] + dim["LifetimeReturnsValue"]).round(2)
    dim["IsRepeatCustomer"] = dim["LifetimeOrders"] >= 2

    max_date = cleaned_df["InvoiceDate"].max()
    dim["RFM_RecencyDays"] = (max_date - dim["LastOrderDate"]).dt.days

    # Compute RFM quintiles only across active customers (LifetimeOrders > 0)
    active_mask = dim["LifetimeOrders"] > 0
    dim["RFM_R_Score"] = 0
    dim["RFM_F_Score"] = 0
    dim["RFM_M_Score"] = 0

    if active_mask.sum() >= 5:
        r_vals = dim.loc[active_mask, "RFM_RecencyDays"]
        f_vals = dim.loc[active_mask, "LifetimeOrders"]
        m_vals = dim.loc[active_mask, "LifetimeGrossSales"]

        dim.loc[active_mask, "RFM_R_Score"] = (
            pd.qcut(r_vals.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
        )
        dim.loc[active_mask, "RFM_F_Score"] = (
            pd.qcut(f_vals.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
        )
        dim.loc[active_mask, "RFM_M_Score"] = (
            pd.qcut(m_vals.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
        )

    dim["RFM_Score"] = (
        dim["RFM_R_Score"].astype(str)
        + dim["RFM_F_Score"].astype(str)
        + dim["RFM_M_Score"].astype(str)
    )
    dim["RFM_Segment"] = dim.apply(assign_rfm_segment, axis=1)

    dim = dim.reset_index()
    dim["FirstOrderDate"] = dim["FirstOrderDate"].dt.strftime("%Y-%m-%d")
    dim["LastOrderDate"] = dim["LastOrderDate"].dt.strftime("%Y-%m-%d")
    return dim


def export_all_reporting_datasets(
    cleaned_df: pd.DataFrame,
    snapshot_dataset: pd.DataFrame,
    best_model: Any,
    threshold: float,
) -> dict[str, str]:
    """Export all Power BI & Streamlit datasets into data/report_data/ and data/processed_data/."""
    ensure_directories()

    # Save full multi-snapshot dataset for reproducibility & Streamlit inspection
    snapshot_dataset.to_parquet(PROCESSED_DATA_DIR / "customer_snapshots.parquet", index=False)

    # 1. Fact Sales table
    fact_cols = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "DateKey",
        "Price",
        "LineAmount",
        "CustomerID",
        "Country",
        "IsValidSale",
        "IsReturn",
        "IsCancellation",
        "IsNonProduct",
        "IsProductSale",
    ]
    fact_df = cleaned_df[fact_cols].copy()
    fact_df["InvoiceDate"] = fact_df["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
    fact_df.to_csv(REPORT_DATA_DIR / "fact_sales.csv", index=False)

    # 2. Dimension tables
    dim_dates = build_dim_dates(cleaned_df)
    dim_dates.to_csv(REPORT_DATA_DIR / "dim_dates.csv", index=False)

    dim_customers = build_dim_customers(cleaned_df)
    dim_customers.to_csv(REPORT_DATA_DIR / "dim_customers.csv", index=False)

    # 3. Predictions (test snapshot only in primary predictions.csv per BRD Section 11 & 12)
    test_snap = snapshot_dataset[snapshot_dataset["split"] == "test"].copy()
    test_probs = best_model.predict_proba(test_snap[FEATURE_COLUMNS])[:, 1]
    test_snap["repeat_purchase_probability"] = np.round(test_probs, 4)
    test_snap["predicted_label"] = (test_probs >= threshold).astype(int)
    test_snap["score_band"] = [assign_score_band(p) for p in test_snap["repeat_purchase_probability"]]

    predictions_export = test_snap[
        [
            "snapshot_date",
            "customer_id",
            "repeat_purchase_probability",
            "predicted_label",
            "split",
            "score_band",
            "recency_days",
            "frequency",
            "monetary",
            "avg_order_value",
            "is_uk",
        ]
    ].sort_values("repeat_purchase_probability", ascending=False)
    predictions_export.to_csv(REPORT_DATA_DIR / "predictions.csv", index=False)

    # 4. Separate evaluation outcomes export (BRD Section 11: future labels kept separate)
    val_and_test = snapshot_dataset[snapshot_dataset["split"].isin(["validation", "test"])].copy()
    vt_probs = best_model.predict_proba(val_and_test[FEATURE_COLUMNS])[:, 1]
    val_and_test["repeat_purchase_probability"] = np.round(vt_probs, 4)
    val_and_test["predicted_label"] = (vt_probs >= threshold).astype(int)
    val_and_test["actual_repeat_purchase"] = val_and_test["repeat_purchase"]

    eval_outcomes = val_and_test[
        [
            "snapshot_date",
            "customer_id",
            "split",
            "repeat_purchase_probability",
            "predicted_label",
            "actual_repeat_purchase",
        ]
    ]
    eval_outcomes.to_csv(REPORT_DATA_DIR / "evaluation_outcomes.csv", index=False)

    # 5. Snapshot dimension metadata
    snap_rows = []
    for (sdate, split_name), grp in snapshot_dataset.groupby(["snapshot_date", "split"]):
        ts = pd.Timestamp(sdate)
        snap_rows.append(
            {
                "snapshot_date": sdate,
                "split": split_name,
                "history_start": (ts - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d"),
                "history_end": (ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "label_start": sdate,
                "label_end": (ts + pd.Timedelta(days=LABEL_DAYS - 1)).strftime("%Y-%m-%d"),
                "customers_scored": int(len(grp)),
                "positive_prevalence": round(float(grp["repeat_purchase"].mean()), 4),
            }
        )
    pd.DataFrame(snap_rows).sort_values("snapshot_date").to_csv(
        REPORT_DATA_DIR / "dim_snapshots.csv", index=False
    )

    # 6. Copy model_comparison.csv into report_data for Power BI Page 3
    model_comp = pd.read_csv(MODEL_EVAL_DIR / "model_comparison.csv")
    model_comp.to_csv(REPORT_DATA_DIR / "model_metrics.csv", index=False)

    return {
        "fact_sales": str(REPORT_DATA_DIR / "fact_sales.csv"),
        "dim_dates": str(REPORT_DATA_DIR / "dim_dates.csv"),
        "dim_customers": str(REPORT_DATA_DIR / "dim_customers.csv"),
        "dim_snapshots": str(REPORT_DATA_DIR / "dim_snapshots.csv"),
        "predictions": str(REPORT_DATA_DIR / "predictions.csv"),
        "evaluation_outcomes": str(REPORT_DATA_DIR / "evaluation_outcomes.csv"),
        "model_metrics": str(REPORT_DATA_DIR / "model_metrics.csv"),
    }
