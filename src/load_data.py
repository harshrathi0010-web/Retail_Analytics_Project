"""Load and standardize raw retail transaction data without modifying source files."""

from __future__ import annotations

import pandas as pd

from src.config import RAW_COMBINED_CSV, RAW_EXCEL_FILES


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw column names to canonical schema."""
    renamed = df.copy()
    renamed.columns = [c.strip().replace(" ", "") for c in renamed.columns]
    # Handle both 'CustomerID' and 'Customer ID' variants cleanly
    if "CustomerID" not in renamed.columns and "Customer_ID" in renamed.columns:
        renamed = renamed.rename(columns={"Customer_ID": "CustomerID"})
    return renamed


def load_raw_transactions(prefer_csv_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load raw transactions from combined CSV or original Excel workbooks.

    Returns the standardized raw DataFrame and profiling metadata.
    """
    if prefer_csv_cache and RAW_COMBINED_CSV.exists():
        df = pd.read_csv(RAW_COMBINED_CSV, low_memory=False)
        source_mode = f"combined_csv ({RAW_COMBINED_CSV.name})"
    else:
        frames = []
        for sheet_label, path in RAW_EXCEL_FILES:
            part = pd.read_excel(path)
            part["SourceSheet"] = sheet_label
            frames.append(part)
        df = pd.concat(frames, ignore_index=True)
        source_mode = "raw_excel_workbooks"

    df = standardize_columns(df)
    profile = {
        "source_mode": source_mode,
        "raw_rows": int(len(df)),
        "raw_columns": list(df.columns),
    }
    return df, profile
