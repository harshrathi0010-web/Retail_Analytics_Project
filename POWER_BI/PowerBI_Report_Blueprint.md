# Power BI Stakeholder Report Blueprint
**Project:** Retail Customer Analytics & Repeat Purchase Prediction  
**Source Currency:** GBP (£) — UCI Online Retail II (Dec 2009 – Dec 2011)  
**Data Location:** `data/report_data/`  
**DAX & Power Query Assets:** [`dax_measures.dax`](dax_measures.dax) | [`power_query_m_scripts.pq`](power_query_m_scripts.pq)

---

## 1. Data Model & Star Schema Relationships

Load the following CSVs from `data/report_data/` using [`power_query_m_scripts.pq`](power_query_m_scripts.pq):

| Table | Role | Grain | Key Column(s) |
|---|---|---|---|
| `fact_sales` | Fact table | 1 row per transaction line (1,033,036 rows) | `DateKey`, `CustomerID`, `Invoice` |
| `dim_dates` | Date dimension | 1 row per calendar day (739 days) | `DateKey` |
| `dim_customers` | Customer dimension | 1 row per identified `CustomerID` (5,942 rows) | `CustomerID` |
| `predictions` | Prediction table | 1 row per scored holdout customer (2,779 rows, test snapshot `2011-09-09`) | `customer_id`, `snapshot_date` |
| `dim_snapshots` | Snapshot metadata | 1 row per temporal snapshot | `snapshot_date` |
| `model_metrics` | Evaluation summary | Observed Validation & Test metrics by model | `model`, `split` |
| `evaluation_outcomes` | Separate outcome log | Actual 90-day outcomes (kept separate from `predictions` per BRD Section 11) | `snapshot_date`, `customer_id` |

### Relationships (Model View)
- `dim_dates[DateKey]` **(1)** ──► **(\*)** `fact_sales[DateKey]` *(Single direction)*
- `dim_customers[CustomerID]` **(1)** ──► **(\*)** `fact_sales[CustomerID]` *(Single direction)*
- `dim_customers[CustomerID]` **(1)** ──► **(0..1)** `predictions[customer_id]` *(Single direction)*
- `dim_snapshots[snapshot_date]` **(1)** ──► **(\*)** `predictions[snapshot_date]` *(Single direction)*
- Keep `model_metrics` and `evaluation_outcomes` disconnected from `predictions` so the reporting layer never implies future outcomes were known at prediction time.

---

## 2. Three Required Report Pages

### Page 1: Sales Overview
* **Slicers (Top/Left Panel):** `dim_dates[YearMonth]` / `dim_dates[Date]` (Between), `fact_sales[Country]` (Dropdown), `fact_sales[IsProductSale]` (Toggle / Filter for All Valid Sales vs Product-Only Sales).
* **KPI Cards (Top Row):**
  - `[Gross Sales]`
  - `[Returns Value]`
  - `[Net Sales]`
  - `[Valid Orders]`
  - `[Active Customers]`
  - `[Average Order Value]`
* **Visuals:**
  1. **Monthly Trend (Line + Clustered Column Chart):** Axis = `dim_dates[YearMonth]`, Line = `[Gross Sales]`, Columns = `[Valid Orders]`.
  2. **Country Breakdown (Horizontal Bar Chart):** Axis = `fact_sales[Country]`, Values = `[Gross Sales]` (add secondary tooltip `[Valid Orders]`, `[Active Customers]`).
  3. **Top Products: Revenue vs Volume (Table / Bar Chart):** `fact_sales[StockCode]`, `fact_sales[Description]`, `[Gross Sales]`, `[Units Sold]`.

### Page 2: Customer Behavior
* **Slicers:** `dim_customers[RFM_Segment]`, `dim_customers[Country]`, `dim_customers[IsRepeatCustomer]`.
* **KPI Cards:** `[Total Identified Customers]`, `[Repeat Customers]`, `[Repeat Rate]`, `[Median Recency Days]`, `[Median Customer Lifetime Spend]`.
* **Visuals:**
  1. **RFM Segments (Clustered Bar Chart):** Axis = `dim_customers[RFM_Segment]`, Values = `[Total Identified Customers]` & `SUM(dim_customers[LifetimeGrossSales])`.
  2. **One-Time vs Repeat Value (Stacked Column / Donut):** `dim_customers[IsRepeatCustomer]` vs `[Total Identified Customers]` and `SUM(dim_customers[LifetimeGrossSales])`.
  3. **Recency & Frequency Distribution (Histograms / Binned Column Charts):** `dim_customers[RFM_RecencyDays]` & `dim_customers[LifetimeOrders]`.
  4. **Customer Detail Table (Drill-through Enabled):** `CustomerID`, `Country`, `RFM_Segment`, `RFM_Score`, `RFM_RecencyDays`, `LifetimeOrders`, `LifetimeGrossSales`, `LifetimeReturnsValue`, `LifetimeNetSales`.

### Page 3: Predictions (Retention Scoring & Evaluation)
* **Banner Note:** *"Holdout Snapshot Date: 2011-09-09 | Prediction Horizon: 90 Days (2011-09-09 to 2011-12-08) | Model: LogisticRegression (Val-tuned threshold = 0.36)"*
* **Slicers:** `predictions[score_band]`, `dim_customers[RFM_Segment]`, `dim_customers[Country]`.
* **KPI Cards:**
  - `[Scored Customers]` (`2,779`)
  - `[Predicted Repeat Buyers]` (`1,730`)
  - `[Predicted Repeat Rate]` (`62.25%`)
  - `[Avg Repeat Probability]`
  - Observed Holdout Metrics (from `model_metrics`): `[Holdout Best ROC AUC]` (`0.7340`), `[Holdout Best PR AUC]` (`0.8277`), `[Holdout F1 Score]` (`0.7380`).
* **Visuals:**
  1. **Customers by Score Band (Bar/Donut Chart):** `predictions[score_band]` (`High (>=0.70)`: 543, `Medium (0.40-0.69)`: 970, `Low (<0.40)`: 1,266) vs `[Scored Customers]`.
  2. **Probability Distribution (Histogram):** Binned `predictions[repeat_purchase_probability]` (0.05 bins) vs Customer Count.
  3. **Model Comparison Table (Observed Holdout Evidence):** `model_metrics` filtered to `split = "test"` showing `model`, `roc_auc`, `pr_auc`, `precision`, `recall`, `f1`, `threshold`.
  4. **Scored Customer Outreach Table:** `predictions[customer_id]`, `dim_customers[Country]`, `dim_customers[RFM_Segment]`, `predictions[repeat_purchase_probability]`, `predictions[score_band]`, `predictions[predicted_label]`, `predictions[recency_days]`, `predictions[frequency]`, `predictions[monetary]`.

### Drill-Through Setup
Create a hidden **Customer Profile Drill-Through** page with `dim_customers[CustomerID]` in the Drill-through field well, displaying customer lifetime KPIs, order history from `fact_sales`, and their latest prediction score from `predictions`.

---

## 3. Mandatory Reconciliation Checklist (Must Match Python Pipeline)

After importing CSVs into Power BI Desktop and adding [`dax_measures.dax`](dax_measures.dax), verify every unfiltered card matches these exact values:

| Metric | Expected Value |
|---|---|
| Gross Sales | **£20,476,260.45** |
| Returns Value | **-£1,462,050.61** |
| Net Sales | **£19,014,209.84** |
| Valid Orders | **40,077** |
| Active Customers (with >=1 valid order) | **5,878** |
| Unidentified Guest Sales (Missing CustomerID) | **£3,101,456.18** |
| Repeat Customers (2+ orders) | **4,255** |
| Repeat Rate | **72.39%** |
| Scored Customers (Test Snapshot 2011-09-09) | **2,779** |
| Predicted Repeat Buyers (t = 0.36) | **1,730** |
| High / Medium / Low Score Bands | **543 / 970 / 1,266** |
| Holdout ROC-AUC / PR-AUC / F1 (t=0.36) | **0.7340 / 0.8277 / 0.7380** |
