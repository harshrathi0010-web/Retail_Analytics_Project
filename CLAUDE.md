# CLAUDE.md — Retail Customer Analytics & Repeat Purchase Prediction

> Project guide and working reference derived from [Retail_Customer_Analytics_BRD_with_Code.docx](source/Retail_Customer_Analytics_BRD_with_Code.docx) and [Retail_Customer_Analytics_Student_Project_Guide.docx](source/Retail_Customer_Analytics_Student_Project_Guide.docx).

## 1. Project Goal
Build an end-to-end, reproducible retail analytics and machine learning solution on the **UCI Online Retail II** dataset (Dec 2009 – Dec 2011, UK-based online retailer, amounts in GBP source currency—never relabel as INR):
1. **Reproducible Data Cleaning & Audit Pipeline (`src/`)**: Clean raw transactions, classify sales/returns/cancellations/non-product lines, log before/after data quality metrics, and reconcile all totals.
2. **Exploratory Data Analysis (`notebook/`)**: Monthly revenue/orders/customer trends, top products and countries (volume vs. revenue), return rates, one-time vs. repeat customers, and RFM behavior.
3. **Time-Aware Repeat-Purchase ML Model (`src/` + `models/`)**: Predict whether an identifiable customer will place at least one valid positive order in the **next 90 days** (`label_days=90`) using only features from a **180-day historical window** (`history_days=180`) on or before a `snapshot_date`.
4. **Interactive Streamlit UI (`app.py`)**: Allow end users and stakeholders to explore sales KPIs, customer RFM segments, model evaluation metrics, live customer prediction lookup, "What-If" simulation, and threshold/campaign sizing.
5. **Stakeholder Power BI Report (`POWER_BI/` + `data/report_data/`)**: Star-schema CSV exports, tested DAX measures reconciling with Python, Power Query M scripts, `.pbip`/TMDL project assets, and documentation for the three required pages (**Sales Overview**, **Customer Behavior**, **Predictions**).

---

## 2. Environments & Commands

Two Python environments exist on this machine (both Python 3.12):
- **`.myenv/`**: Project virtual environment (`pandas 3.0.6`, `scikit-learn 1.9.1`, `numpy`, `matplotlib`, `seaborn`, `openpyxl`, `ipykernel`).
- **System Python (`C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`)**: Configured in `.vscode/settings.json` and contains **`streamlit 1.64.0`**, `plotly 7.1.0`, `altair 6.3.0`, `scikit-learn 1.9.0`, `pandas 3.0.5`, `joblib 1.6.0`, `uvicorn 0.53.0`.

> **Important**: Train and serialize models with the same `scikit-learn` version or verify compatibility when loading in Streamlit (or run pipeline & Streamlit with System Python, or keep scikit-learn compatible). Always test loading `models/repeat_purchase_model.joblib` under System Python before launching Streamlit.

Common commands:
```powershell
# Run full end-to-end pipeline (clean -> features/labels -> train/eval -> exports)
python -m src.run_pipeline

# Launch interactive Streamlit app
streamlit run app.py
```

---

## 3. Repository Layout

```text
ML_Retail_Project/
├── CLAUDE.md                        # This project guide
├── README.md                        # Stakeholder & reviewer documentation
├── requirements.txt                 # Python dependencies
├── app.py                           # Interactive Streamlit UI (multi-page / tabbed)
├── EDA4_model.ipynb                 # Legacy model experiment notebook (replaced/aligned by src/)
├── data/
│   ├── raw_data/                    # IMMUTABLE raw source workbooks (sheet1.xlsx, sheet 2.xlsx)
│   ├── processed_data/              # Cleaned transactions, feature snapshots, evaluation artifacts
│   ├── report_data/                 # Star-schema CSVs & predictions.csv for Power BI & Streamlit
│   ├── retail_data.csv              # Raw combined sheets (1,067,371 rows)
│   └── sales_df.csv                 # Intermediate deduplicated CSV (1,033,036 rows)
├── models/                          # Saved sklearn Pipeline (.joblib), feature schema, model card JSON
├── notebook/
│   ├── EDA1.ipynb                   # Raw Excel ingestion -> retail_data.csv
│   ├── EDA2.ipynb                   # Deduplication & transaction classification exploration
│   └── EDA3.ipynb                   # Feature/outlier exploration
├── reports/
│   ├── data_quality/                # Data quality logs & before/after reconciliation tables
│   ├── model_evaluation/            # Metrics comparison, confusion matrix, ROC/PR, threshold curves
│   └── figures/                     # Saved static charts for reports/slides
├── POWER_BI/                        # Power BI assets (.pbip/.pbix, DAX measures, M queries, guide)
├── source/                          # Original BRD & Student Project Guide (.docx)
└── src/                             # Deterministic, modular production Python pipeline
    ├── __init__.py
    ├── config.py
    ├── load_data.py
    ├── clean_data.py
    ├── build_features.py
    ├── build_labels.py
    ├── train_model.py
    ├── evaluate_model.py
    ├── export_predictions.py
    └── run_pipeline.py
```

---

## 4. Data & Business Definitions (Single Source of Truth)

Raw files in `data/raw_data/` (`sheet1.xlsx`: 525,461 rows; `sheet 2.xlsx`: 541,910 rows; combined: 1,067,371 rows from `2009-12-01` to `2011-12-09`) must **never** be modified.

### Transaction Classification Rules (Shared by Python, Streamlit, and Power BI)
1. **Exact Duplicates**: `34,335` exact duplicate rows are removed first (`1,067,371 -> 1,033,036` rows), after verifying that same-invoice repeated lines with distinct quantities/prices are legitimate, while full-row identical duplicates are logging artifacts.
2. **Standardization**:
   - `Invoice`: string, stripped.
   - `StockCode`: string, stripped.
   - `CustomerID`: nullable string / integer ID (`NaN` preserved where missing; **never** imputed).
   - `InvoiceDate`: parsed `datetime64`.
   - `Country`: string, stripped.
   - `LineAmount`: `Quantity * Price` (GBP).
3. **Flags**:
   - `IsCancellation`: `Invoice` starts with `"C"` (case-insensitive).
   - `IsReturn`: `IsCancellation` OR `Quantity < 0`.
   - `IsNonProduct`: `StockCode` does not match standard 5-digit product pattern `^\d{5}[A-Za-z]*$` (flags `M`, `DOT`, `POST`, `AMAZONFEE`, `C2`, `B`, `ADJUST`, `ADJUST2`, `BANK CHARGES`, `D`, `S`, `TEST001`, `gift_0001_*`, etc.).
   - `IsValidSale`: `(~IsCancellation) & (Quantity > 0) & (Price > 0)`.
   - `IsOther`: `(~IsValidSale) & (~IsReturn)` (e.g., zero/negative price write-offs or stock adjustments).
4. **KPI Definitions**:
   - **Order**: Distinct `Invoice` where `IsValidSale == True`.
   - **Gross Sales**: `SUM(LineAmount)` where `IsValidSale == True`.
   - **Returns Value**: `SUM(LineAmount)` where `IsReturn == True` (negative values).
   - **Net Sales**: `Gross Sales + Returns Value` (explicitly documented; returns never silently counted as sales).
   - **Active Customers**: Distinct non-null `CustomerID` where `IsValidSale == True`.
   - **Repeat Customer (Historical)**: Active customer with `>= 2` distinct valid orders.
   - **Repeat Purchase (ML Target)**: `1` if the customer has `>= 1` valid order (`IsValidSale == True`) in `[snapshot_date, snapshot_date + 90 days)`, else `0`.
5. **Missing `CustomerID` Handling**:
   - Excluded from customer-level RFM and ML modeling (must be logged with exact row count and GBP revenue removed).
   - Retained in aggregate Sales Overview metrics (total Gross Sales, Orders, Countries) with clear labeling of identified vs. guest/unidentified revenue.

---

## 5. Machine Learning Protocol (Leakage-Safe & Time-Ordered)

**Important fix over legacy `EDA4_model.ipynb`**: `EDA4_model.ipynb` used a single snapshot and a random `train_test_split`, and assumed `sales_df.csv` was already filtered. The production pipeline in `src/` enforces the BRD protocol:

1. **Temporal Snapshot Design** (dataset span: `2009-12-01` to `2011-12-09`):
   - **Feature window**: 180 days strictly *before* `snapshot_date`: `[snapshot_date - 180d, snapshot_date)`.
   - **Label window**: 90 days starting *at* `snapshot_date`: `[snapshot_date, snapshot_date + 90d)`.
   - **Eligibility**: Customers with `>= 1` valid order (`IsValidSale == True`) and non-null `CustomerID` in the 180-day history window.
   - **Time-ordered splits (zero test-label leakage)**:
     - **Train snapshots**: `2010-06-01`, `2010-09-01`, `2010-12-01`, `2011-03-01` (all train labels end by `2011-05-30`, before validation begins).
     - **Validation snapshot**: `2011-06-01` (features `2010-12-03`–`2011-06-01`, labels `2011-06-01`–`2011-08-30`). Used for model selection and threshold tuning.
     - **Test (Holdout) snapshot**: `2011-09-09` (features `2011-03-13`–`2011-09-09`, labels `2011-09-09`–`2011-12-08`, completely inside observed data up to `2011-12-09 12:50:00`).
   - Report customer overlap across splits and positive-class prevalence per split.
2. **Candidate Features (Computed strictly as of `snapshot_date`)**:
   - `recency_days`: days from last valid order in 180d window to `snapshot_date`
   - `tenure_days`: days from first valid order in 180d window to `snapshot_date`
   - `purchase_span_days`: `tenure_days - recency_days`
   - `frequency`: distinct valid orders in 180d window
   - `monetary`: total valid spend in 180d window
   - `avg_order_value`, `max_order_value`, `avg_items_per_order`, `n_unique_products`, `avg_unit_price`
   - `avg_days_between_orders`: mean inter-purchase gap in days (filled with `180` or `tenure_days` for single-order customers)
   - `orders_last_30d`, `spend_last_30d`, `orders_last_90d`, `spend_last_90d`
   - `return_events_180d`: count of distinct return/cancellation invoices in 180d window
   - `is_uk`: `1` if modal country is `United Kingdom`, else `0`
3. **Models & Baselines**:
   - Baseline 1: **Majority-class** (`DummyClassifier(strategy="most_frequent")`)
   - Baseline 2: **Recency rule** (score inversely proportional to `recency_days`; binary rule e.g. `recency_days <= 60`)
   - Model 1: **Logistic Regression** (`SimpleImputer` + `log1p` on skewed positive features + `StandardScaler` + `LogisticRegression(class_weight="balanced", random_state=42)`)
   - Model 2: **Random Forest** (`SimpleImputer` + `RandomForestClassifier(class_weight="balanced", random_state=42)`)
   - Model 3: **HistGradientBoosting** (`HistGradientBoostingClassifier(random_state=42)`)
   - **Rule**: Fit all preprocessing strictly on training data only.
4. **Evaluation Metrics**:
   - Positive-class prevalence, ROC-AUC, PR-AUC (Average Precision), Precision, Recall, F1, Confusion Matrix at chosen threshold, and threshold trade-off table. Never rely on accuracy alone.
   - Inspect feature importance / coefficients cautiously (associations, not causal effects).
5. **Prediction & Evaluation Exports (BRD Section 11)**:
   - `data/report_data/predictions.csv`: `snapshot_date, customer_id, repeat_purchase_probability, predicted_label, split` (+ `score_band` for Power BI).
   - `data/report_data/evaluation_outcomes.csv`: separate file containing actual outcomes (`actual_repeat_purchase`) so Power BI's scoring layer never implies future outcomes were known at prediction time.

---

## 6. Power BI Report Specification (3 Required Pages)

- **Star Schema**:
  - `dim_dates` (1) -> (*) `fact_sales`
  - `dim_customers` (1) -> (*) `fact_sales`
  - `dim_customers` (1) -> (*) `predictions` (single latest test snapshot per customer, or bridged via `dim_snapshots` if multiple snapshots are retained)
- **Required Pages**:
  1. **Sales Overview**: Gross Revenue, Net Sales, Orders, Active Customers, Monthly trend, Country & Product breakdown, Date & Country slicers.
  2. **Customer Behavior**: Repeat Rate, Recency & Frequency distributions, RFM Segments, Cohort/Customer table.
  3. **Predictions**: Customers by Score Band (`High >= 0.70`, `Medium 0.40–0.69`, `Low < 0.40`), Scored Customer table, Probability distribution, and Observed Holdout Evaluation Metrics (clearly labeled by test period `2011-09-09` to `2011-12-08`).

---

## 7. Known Limitations & Disclosures
- Single historical UK-based online retailer (2009–2011); scores and insights may not generalize to other businesses or eras.
- ~22.1% of deduplicated rows lack `CustomerID` and cannot enter customer-level ML.
- Return/cancellation matching to original invoices is approximate when return lines occur without explicit invoice references.
- Prediction probabilities reflect statistical associations, not causal drivers.
