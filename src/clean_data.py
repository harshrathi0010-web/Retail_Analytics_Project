"""Clean transactions, apply BRD classification rules, and log data quality metrics."""

from __future__ import annotations

import json
import pandas as pd

from src.config import DATA_QUALITY_DIR, PROCESSED_DATA_DIR, ensure_directories
from src.load_data import load_raw_transactions

NON_PRODUCT_CODES = {
    "M",
    "DOT",
    "POST",
    "AMAZONFEE",
    "C2",
    "B",
    "ADJUST",
    "ADJUST2",
    "BANK CHARGES",
    "D",
    "S",
    "CRUK",
    "PADS",
    "TEST001",
    "TEST002",
}


def clean_transactions(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Deduplicate, normalize types, classify rows, and collect audit statistics."""
    raw_rows = int(len(raw_df))
    exact_duplicates = int(raw_df.duplicated().sum())
    df = raw_df.drop_duplicates().copy()

    # Standardize fields without mutating raw source
    df["Invoice"] = df["Invoice"].astype("string").str.strip()
    df["StockCode"] = df["StockCode"].astype("string").str.strip()
    df["Description"] = df["Description"].astype("string").str.strip()
    df["Country"] = df["Country"].astype("string").str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    bad_dates = int(df["InvoiceDate"].isna().sum())

    # Preserve missing CustomerID as NA; format non-null IDs cleanly as Int64
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce").astype("Int64")

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").astype("int32")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce").astype("float64")
    df["LineAmount"] = (df["Quantity"] * df["Price"]).round(4)

    # Documented transaction classification flags (BRD Section 6 & 7)
    df["IsCancellation"] = df["Invoice"].str.upper().str.startswith("C", na=False)
    df["IsReturn"] = df["IsCancellation"] | (df["Quantity"] < 0)
    df["IsValidSale"] = (~df["IsCancellation"]) & (df["Quantity"] > 0) & (df["Price"] > 0)
    df["IsOther"] = (~df["IsValidSale"]) & (~df["IsReturn"])

    # Flag non-product operational codes (postage, fees, manual adjustments, tests)
    is_standard_product = df["StockCode"].str.match(r"^\d{5}[A-Za-z]*$", na=False)
    is_explicit_non_product = df["StockCode"].str.upper().isin(NON_PRODUCT_CODES)
    df["IsNonProduct"] = (~is_standard_product) | is_explicit_non_product
    df["IsProductSale"] = df["IsValidSale"] & (~df["IsNonProduct"])

    # Calendar attributes for downstream analysis & Power BI reconciliation
    df["DateKey"] = df["InvoiceDate"].dt.strftime("%Y-%m-%d")
    df["Year"] = df["InvoiceDate"].dt.year.astype("int16")
    df["Month"] = df["InvoiceDate"].dt.month.astype("int8")
    df["YearMonth"] = df["InvoiceDate"].dt.strftime("%Y-%m")

    valid_mask = df["IsValidSale"]
    return_mask = df["IsReturn"]
    missing_cid_mask = df["CustomerID"].isna()

    gross_sales = float(df.loc[valid_mask, "LineAmount"].sum())
    returns_value = float(df.loc[return_mask, "LineAmount"].sum())
    net_sales = float(gross_sales + returns_value)

    valid_missing_cid = valid_mask & missing_cid_mask
    valid_known_cid = valid_mask & (~missing_cid_mask)

    audit = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_duplicates,
        "deduplicated_rows": int(len(df)),
        "bad_dates": bad_dates,
        "date_min": df["InvoiceDate"].min().isoformat(),
        "date_max": df["InvoiceDate"].max().isoformat(),
        "valid_sale_rows": int(valid_mask.sum()),
        "return_rows": int(return_mask.sum()),
        "cancellation_rows": int(df["IsCancellation"].sum()),
        "other_non_sale_rows": int(df["IsOther"].sum()),
        "non_product_valid_sale_rows": int((valid_mask & df["IsNonProduct"]).sum()),
        "non_product_valid_sale_gbp": round(float(df.loc[valid_mask & df["IsNonProduct"], "LineAmount"].sum()), 2),
        "missing_customer_id_total_rows": int(missing_cid_mask.sum()),
        "missing_customer_id_valid_sale_rows": int(valid_missing_cid.sum()),
        "missing_customer_id_valid_sale_gbp": round(float(df.loc[valid_missing_cid, "LineAmount"].sum()), 2),
        "known_customer_valid_sale_rows": int(valid_known_cid.sum()),
        "known_customer_valid_sale_gbp": round(float(df.loc[valid_known_cid, "LineAmount"].sum()), 2),
        "gross_sales_gbp": round(gross_sales, 2),
        "returns_value_gbp": round(returns_value, 2),
        "net_sales_gbp": round(net_sales, 2),
        "distinct_valid_orders": int(df.loc[valid_mask, "Invoice"].nunique()),
        "distinct_active_customers": int(df.loc[valid_known_cid, "CustomerID"].nunique()),
        "distinct_countries": int(df.loc[valid_mask, "Country"].nunique()),
    }
    return df, audit


def save_cleaned_outputs(df: pd.DataFrame, audit: dict, source_profile: dict) -> None:
    """Persist cleaned transaction dataset and data quality audit logs."""
    ensure_directories()
    full_audit = {**source_profile, **audit}

    # Parquet preserves exact dtypes (including nullable Int64 CustomerID) and loads rapidly
    df.to_parquet(PROCESSED_DATA_DIR / "cleaned_transactions.parquet", index=False)

    # Save JSON audit log
    with open(DATA_QUALITY_DIR / "data_quality_log.json", "w", encoding="utf-8") as f:
        json.dump(full_audit, f, indent=2)

    # Save tabular summary for Power BI & Streamlit
    summary_rows = [
        {"Stage": "1. Raw Combined Workbook", "Rows": full_audit["raw_rows"], "Revenue_GBP": None, "Notes": full_audit["source_mode"]},
        {"Stage": "2. After Exact Dedup", "Rows": full_audit["deduplicated_rows"], "Revenue_GBP": None, "Notes": f"Removed {full_audit['exact_duplicates_removed']:,} exact duplicates"},
        {"Stage": "3. Valid Positive Sales (All)", "Rows": full_audit["valid_sale_rows"], "Revenue_GBP": full_audit["gross_sales_gbp"], "Notes": "~IsCancellation & Quantity>0 & Price>0"},
        {"Stage": "4. Returns / Cancellations", "Rows": full_audit["return_rows"], "Revenue_GBP": full_audit["returns_value_gbp"], "Notes": "Invoice starts with C or Quantity<0"},
        {"Stage": "5. Other (Price<=0 / Write-offs)", "Rows": full_audit["other_non_sale_rows"], "Revenue_GBP": 0.0, "Notes": "Neither valid sale nor return"},
        {"Stage": "6. Valid Sales - Missing CustomerID", "Rows": full_audit["missing_customer_id_valid_sale_rows"], "Revenue_GBP": full_audit["missing_customer_id_valid_sale_gbp"], "Notes": "Retained in aggregate sales; excluded from customer ML"},
        {"Stage": "7. Valid Sales - Known CustomerID", "Rows": full_audit["known_customer_valid_sale_rows"], "Revenue_GBP": full_audit["known_customer_valid_sale_gbp"], "Notes": "Eligible for RFM and customer-level ML"},
    ]
    pd.DataFrame(summary_rows).to_csv(DATA_QUALITY_DIR / "data_quality_summary.csv", index=False)


def run_cleaning() -> tuple[pd.DataFrame, dict]:
    """Execute full load + clean + audit export step."""
    raw_df, source_profile = load_raw_transactions(prefer_csv_cache=True)
    cleaned_df, audit = clean_transactions(raw_df)
    save_cleaned_outputs(cleaned_df, audit, source_profile)
    return cleaned_df, audit


if __name__ == "__main__":
    _, audit = run_cleaning()
    print(json.dumps(audit, indent=2))
