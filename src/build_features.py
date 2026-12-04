"""Build leakage-safe 180-day customer snapshot features strictly before snapshot_date."""

from __future__ import annotations

import pandas as pd

from src.config import FEATURE_COLUMNS, HISTORY_DAYS


def build_customer_features(
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    history_days: int = HISTORY_DAYS,
) -> pd.DataFrame:
    """Compute one row of features per active customer using [snapshot - history_days, snapshot).

    Only transactions strictly prior to snapshot_date are included to prevent temporal leakage.
    """
    snap_ts = pd.Timestamp(snapshot_date)
    hist_start = snap_ts - pd.Timedelta(days=history_days)

    known_window = transactions[
        (transactions["InvoiceDate"] >= hist_start)
        & (transactions["InvoiceDate"] < snap_ts)
        & (transactions["CustomerID"].notna())
    ]

    valid_hist = known_window[known_window["IsValidSale"]].copy()
    if valid_hist.empty:
        return pd.DataFrame(columns=["snapshot_date", "customer_id", *FEATURE_COLUMNS])

    # Invoice-level aggregation for order-level metrics
    invoices = (
        valid_hist.groupby(["CustomerID", "Invoice"], as_index=False)
        .agg(
            OrderDate=("InvoiceDate", "max"),
            OrderValue=("LineAmount", "sum"),
            OrderItems=("Quantity", "sum"),
            UniqueStockCodes=("StockCode", "nunique"),
        )
        .sort_values(["CustomerID", "OrderDate"])
    )

    cust_grp = valid_hist.groupby("CustomerID")
    inv_grp = invoices.groupby("CustomerID")

    feats = pd.DataFrame(index=inv_grp.size().index)
    feats.index.name = "customer_id"

    last_order = inv_grp["OrderDate"].max()
    first_order = inv_grp["OrderDate"].min()

    feats["recency_days"] = (snap_ts - last_order).dt.total_seconds() / 86400.0
    feats["tenure_days"] = (snap_ts - first_order).dt.total_seconds() / 86400.0
    feats["purchase_span_days"] = (last_order - first_order).dt.total_seconds() / 86400.0

    feats["frequency"] = inv_grp["Invoice"].nunique()
    feats["monetary"] = inv_grp["OrderValue"].sum()
    feats["avg_order_value"] = inv_grp["OrderValue"].mean()
    feats["max_order_value"] = inv_grp["OrderValue"].max()
    feats["avg_items_per_order"] = inv_grp["OrderItems"].mean()
    feats["n_unique_products"] = cust_grp["StockCode"].nunique()
    feats["avg_unit_price"] = cust_grp["Price"].mean()

    # Mean gap in days between consecutive orders; single-order customers receive history_days
    order_gaps = inv_grp["OrderDate"].apply(lambda s: s.diff().dt.total_seconds().dropna() / 86400.0)
    if len(order_gaps) > 0:
        feats["avg_days_between_orders"] = order_gaps.groupby(level=0).mean()
    else:
        feats["avg_days_between_orders"] = pd.Series(dtype="float64", index=feats.index)
    feats["avg_days_between_orders"] = feats["avg_days_between_orders"].fillna(float(history_days))

    # Recent sub-windows within the 180-day history window
    for window_days in (30, 90):
        win_start = snap_ts - pd.Timedelta(days=window_days)
        recent = valid_hist[valid_hist["InvoiceDate"] >= win_start]
        feats[f"orders_last_{window_days}d"] = recent.groupby("CustomerID")["Invoice"].nunique()
        feats[f"spend_last_{window_days}d"] = recent.groupby("CustomerID")["LineAmount"].sum()

    # Return / cancellation events strictly within the 180-day historical window
    returns_hist = known_window[known_window["IsReturn"]]
    feats["return_events_180d"] = returns_hist.groupby("CustomerID")["Invoice"].nunique()

    # Modal country in history window
    modal_country = cust_grp["Country"].agg(lambda s: s.mode().iat[0])
    feats["is_uk"] = (modal_country == "United Kingdom").astype(int)

    feats = feats.fillna(0.0).reset_index()
    feats["customer_id"] = feats["customer_id"].astype("int64")
    feats.insert(0, "snapshot_date", snap_ts.strftime("%Y-%m-%d"))

    # Round float columns cleanly while preserving precision
    for col in FEATURE_COLUMNS:
        if col not in ("frequency", "n_unique_products", "orders_last_30d", "orders_last_90d", "return_events_180d", "is_uk"):
            feats[col] = feats[col].round(4)
        else:
            feats[col] = feats[col].astype("int64")

    return feats[["snapshot_date", "customer_id", *FEATURE_COLUMNS]]
