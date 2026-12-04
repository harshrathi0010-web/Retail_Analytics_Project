# Retail Customer Analytics & Repeat Purchase Prediction

End-to-end retail data engineering, exploratory customer analytics, time-aware repeat-purchase machine learning, interactive Streamlit application, and Power BI reporting suite built on the **UCI Online Retail II** dataset (Dec 2009 – Dec 2011).

---

## 1. Quickstart & Reproduction

### Prerequisites
- Python 3.12 (with `pandas`, `numpy`, `scikit-learn`, `joblib`, `openpyxl`, `pyarrow`, `matplotlib`, `seaborn`, `streamlit>=1.57`, `altair`)

```powershell
# 1. Install dependencies (if needed)
pip install -r requirements.txt

# 2. Run the full deterministic pipeline (clean -> snapshots -> train -> evaluate -> Power BI exports)
python -m src.run_pipeline

# 3. Launch the interactive Streamlit UI
streamlit run app.py
```

---

## 2. Business Definitions & Data Quality Rules

Raw workbooks in [data/raw_data/](data/raw_data/) (`sheet1.xlsx` and `sheet 2.xlsx`, totaling `1,067,371` rows) remain untouched. Every metric across Python, Streamlit, and Power BI follows one documented rule set:

- **Exact Duplicate Removal:** `34,335` exact full-row duplicates removed (`1,067,371 -> 1,033,036` rows).
- **Order:** Distinct `Invoice` where `IsValidSale = True`.
- **Valid Sale (`IsValidSale`):** `~IsCancellation & (Quantity > 0) & (Price > 0)` (`1,007,913` rows).
- **Return / Cancellation (`IsReturn`):** `Invoice` starts with `"C"` OR `Quantity < 0` (`22,497` rows; `19,104` cancellation lines).
- **Non-Product Lines (`IsNonProduct`):** `StockCode` not matching 5-digit product codes or in operational fee/postage codes (`M`, `DOT`, `POST`, `AMAZONFEE`, `C2`, `B`, `ADJUST`, `BANK CHARGES`, etc.) — `4,699` valid-sale rows (`£833,568.30`). Flagged via `IsProductSale` so analysts can toggle product-only views.
- **Gross Sales:** `£20,476,260.45` (source currency GBP; never relabeled as INR).
- **Returns Value:** `-£1,462,050.61`.
- **Net Sales:** `£19,014,209.84` (`Gross Sales + Returns Value`).
- **Missing `CustomerID` Impact:** `228,488` valid-sale rows (`£3,101,456.18`, ~15.1% of Gross Sales) lack a `CustomerID`. Per the BRD, these are **retained in aggregate sales totals** and **excluded from customer-level RFM and ML modeling**.

Full audit logs are saved in [reports/data_quality/data_quality_log.json](reports/data_quality/data_quality_log.json) and [reports/data_quality/data_quality_summary.csv](reports/data_quality/data_quality_summary.csv).

---

## 3. Key Analytical Findings (Verified Against Cleaned Data)

1. **Strong Q4 Seasonality:** Monthly Gross Sales peaked in **November 2011 at £1,503,866.78** (`2,769` orders), more than 2.7× the February 2010 trough (`£551,504.73`, `1,201` orders).
2. **UK Revenue Dominance with High-Value European Markets:** The **United Kingdom** accounts for **85.03%** of Gross Sales (`£17.41M`, `36,535` orders), followed by **EIRE (3.22%)**, **Netherlands (2.71%)**, **Germany (2.08%)**, **France (1.71%)**, and **Australia (0.83%)**.
3. **Revenue vs. Unit Volume Leaders Differ:** Top revenue product is *Regency Cakestand 3 Tier* (`22423`, **£330,590.32** across `26,478` units), whereas top unit-volume product is *World War 2 Gliders Asstd Designs* (`84077`, **106,139 units** generating `£24,445.61`).
4. **High Repeat Purchasing Concentration:** Out of `5,878` active identified customers, **4,255 (72.39%)** placed 2 or more valid orders over the 24-month period.
5. **Pareto Value Concentration in Champions & At-Risk Retention Pool:** The `1,289` **Champions** generate **£11.82M** (68% of identified customer gross sales), while **223 "Can't Lose Them"** (`£982K`) and **1,311 "At Risk"** (`£979K`) customers represent nearly **£1.96M** in historical value needing targeted retention.

---

## 4. Machine Learning Design & Holdout Results

### Leakage-Safe Temporal Protocol
- **Prediction Unit:** One active identified customer at snapshot `T`, using **180 days** strictly before `T` (`[T - 180d, T)`) for 17 behavioral features and **90 days** after `T` (`[T, T + 90d)`) for the binary `repeat_purchase` target.
- **Time-Ordered Splits (Zero Test-Label Leakage):**
  - **Train:** `2010-06-01`, `2010-09-01`, `2010-12-01`, `2011-03-01` (`12,328` rows, `4,522` unique customers, prevalence `47.22%`; all train labels finish by `2011-05-30`).
  - **Validation:** `2011-06-01` (`2,659` customers, prevalence `50.06%`; used for model & threshold selection).
  - **Test (Holdout):** `2011-09-09` (`2,779` customers, label window `2011-09-09` to `2011-12-08`, prevalence `61.50%`).

### Holdout Evaluation Comparison (`2011-09-09` Snapshot)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| **LogisticRegression (Val-Tuned)** | **0.7340** | **0.8277** | **0.7335** | **0.7425** | **0.7380** | **0.36** |
| LogisticRegression (Default) | 0.7340 | 0.8277 | 0.8098 | 0.5606 | 0.6625 | 0.50 |
| HistGradientBoosting | 0.7288 | 0.8269 | 0.8220 | 0.5108 | 0.6301 | 0.50 |
| RandomForest | 0.7287 | 0.8259 | 0.8073 | 0.5541 | 0.6572 | 0.50 |
| RecencyRuleBaseline | 0.6576 | 0.7273 | 0.6897 | 0.7636 | 0.7248 | 0.50 |
| MajorityBaseline | 0.5000 | 0.6150 | 0.0000 | 0.0000 | 0.0000 | 0.50 |

- **Top Predictive Associations (Permutation ROC-AUC Drop):** `frequency` (`0.1785`), `avg_order_value` (`0.1374`), `orders_last_90d` (`0.0657`), `max_order_value` (`0.0254`), and `monetary` (`0.0119`).
- **Threshold Trade-off:** Raising threshold to `0.50` improves outreach precision (`81.0%`) for high-cost campaigns; using the validation-tuned `0.36` balances precision (`73.4%`) and recall (`74.3%`) across `1,730` flagged customers.

---

## 5. Streamlit Interactive UI & Power BI Reporting

- **Streamlit App ([app.py](app.py)):** 4 interactive views (`Repeat predictor` with Customer Lookup, What-If Simulator, and Batch CSV Scoring; `Sales overview`; `Customer behavior`; `Model & quality audit`).
- **Power BI Assets ([POWER_BI/](POWER_BI/)):**
  - Star-schema exports in [data/report_data/](data/report_data/) (`fact_sales.csv`, `dim_dates.csv`, `dim_customers.csv`, `dim_snapshots.csv`, `predictions.csv`, `evaluation_outcomes.csv`, `model_metrics.csv`).
  - DAX measures in [POWER_BI/dax_measures.dax](POWER_BI/dax_measures.dax), Power Query M scripts in [POWER_BI/power_query_m_scripts.pq](POWER_BI/power_query_m_scripts.pq), and 3-page layout & reconciliation checklist in [POWER_BI/PowerBI_Report_Blueprint.md](POWER_BI/PowerBI_Report_Blueprint.md).

---

## 6. Limitations & Disclosures
- **Single Historical Retailer:** Data covers one UK-based online giftware retailer from 2009–2011; results and probabilities may not generalize to other businesses or time periods.
- **Seasonal Prevalence Shift:** Holdout label window falls in Q4 (`2011-09-09`–`2011-12-08`), raising baseline repeat prevalence to `61.5%` compared to `47.2%`–`50.1%` earlier in the year.
- **Guest Transactions:** ~15.1% of valid revenue lacks `CustomerID` and is excluded from customer-level ML.
- **Non-Causal Associations:** Model scores and feature importances reflect historical statistical associations, not causal treatment effects.
