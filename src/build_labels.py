"""Build future 90-day repeat-purchase labels and assemble temporal ML splits."""

from __future__ import annotations

import pandas as pd

from src.build_features import build_customer_features
from src.config import (
    HISTORY_DAYS,
    LABEL_DAYS,
    TEST_SNAPSHOT,
    TRAIN_SNAPSHOTS,
    VAL_SNAPSHOT,
)


def build_repeat_target(
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    label_days: int = LABEL_DAYS,
) -> set[int]:
    """Return CustomerIDs placing >=1 valid positive order in [snapshot, snapshot + label_days)."""
    snap_ts = pd.Timestamp(snapshot_date)
    label_end = snap_ts + pd.Timedelta(days=label_days)

    max_observed = transactions["InvoiceDate"].max()
    if label_end > max_observed + pd.Timedelta(days=1):
        raise ValueError(
            f"Incomplete label window for snapshot {snap_ts.date()}: "
            f"needs {label_end.date()}, max observed is {max_observed.date()}."
        )

    future_valid = transactions[
        (transactions["InvoiceDate"] >= snap_ts)
        & (transactions["InvoiceDate"] < label_end)
        & (transactions["IsValidSale"])
        & (transactions["CustomerID"].notna())
    ]
    return set(future_valid["CustomerID"].astype("int64").unique())


def build_snapshot_dataset(
    transactions: pd.DataFrame,
    snapshot_date: str,
    split_name: str,
    history_days: int = HISTORY_DAYS,
    label_days: int = LABEL_DAYS,
) -> pd.DataFrame:
    """Create labeled feature table for one snapshot date."""
    feats = build_customer_features(transactions, snapshot_date, history_days=history_days)
    buyers = build_repeat_target(transactions, snapshot_date, label_days=label_days)
    feats["repeat_purchase"] = feats["customer_id"].isin(buyers).astype("int64")
    feats["split"] = split_name
    return feats


def build_temporal_splits(transactions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build strictly time-ordered train, validation, and test datasets."""
    frames = []
    for snap in TRAIN_SNAPSHOTS:
        frames.append(build_snapshot_dataset(transactions, snap, "train"))
    frames.append(build_snapshot_dataset(transactions, VAL_SNAPSHOT, "validation"))
    frames.append(build_snapshot_dataset(transactions, TEST_SNAPSHOT, "test"))

    full_df = pd.concat(frames, ignore_index=True)

    train_cids = set(full_df.loc[full_df["split"] == "train", "customer_id"])
    val_cids = set(full_df.loc[full_df["split"] == "validation", "customer_id"])
    test_cids = set(full_df.loc[full_df["split"] == "test", "customer_id"])

    split_summary = {
        "train_snapshots": TRAIN_SNAPSHOTS,
        "validation_snapshot": VAL_SNAPSHOT,
        "test_snapshot": TEST_SNAPSHOT,
        "history_days": HISTORY_DAYS,
        "label_days": LABEL_DAYS,
        "splits": {},
        "customer_overlap": {
            "train_and_validation": int(len(train_cids & val_cids)),
            "train_and_test": int(len(train_cids & test_cids)),
            "validation_and_test": int(len(val_cids & test_cids)),
        },
    }
    for split_name in ("train", "validation", "test"):
        sub = full_df[full_df["split"] == split_name]
        split_summary["splits"][split_name] = {
            "rows": int(len(sub)),
            "unique_customers": int(sub["customer_id"].nunique()),
            "positive_count": int(sub["repeat_purchase"].sum()),
            "positive_prevalence": round(float(sub["repeat_purchase"].mean()), 4),
        }

    return full_df, split_summary
