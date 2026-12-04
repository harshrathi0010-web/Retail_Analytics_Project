// ============================================================================
// Power Query M Scripts — Retail Customer Analytics
// Instructions:
//   1. Create a Power Query Parameter named `DataFolder` (Text) set to:
//      C:\Users\DELL\Desktop\ML_Retail_Project\data\report_data
//   2. Paste each query below into Power BI Desktop -> Transform Data -> Blank Query
// ============================================================================

// --- Query 1: dim_dates ---
let
    Source = Csv.Document(File.Contents(DataFolder & "\dim_dates.csv"), [Delimiter=",", Columns=11, Encoding=65001, QuoteStyle=QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    Typed = Table.TransformColumnTypes(PromotedHeaders, {
        {"DateKey", type text}, {"Date", type date}, {"Year", Int64.Type},
        {"Quarter", type text}, {"Month", Int64.Type}, {"MonthName", type text},
        {"YearMonth", type text}, {"Day", Int64.Type}, {"DayOfWeek", Int64.Type},
        {"DayName", type text}, {"IsWeekend", type logical}
    })
in
    Typed

// --- Query 2: dim_customers ---
let
    Source = Csv.Document(File.Contents(DataFolder & "\dim_customers.csv"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    Typed = Table.TransformColumnTypes(PromotedHeaders, {
        {"CustomerID", Int64.Type}, {"Country", type text},
        {"FirstOrderDate", type date}, {"LastOrderDate", type date},
        {"LifetimeOrders", Int64.Type}, {"LifetimeGrossSales", type number},
        {"LifetimeUnits", Int64.Type}, {"UniqueProducts", Int64.Type},
        {"LifetimeReturnsValue", type number}, {"LifetimeReturnEvents", Int64.Type},
        {"LifetimeNetSales", type number}, {"IsRepeatCustomer", type logical},
        {"RFM_RecencyDays", Int64.Type}, {"RFM_R_Score", Int64.Type},
        {"RFM_F_Score", Int64.Type}, {"RFM_M_Score", Int64.Type},
        {"RFM_Score", type text}, {"RFM_Segment", type text}
    })
in
    Typed

// --- Query 3: fact_sales ---
let
    Source = Csv.Document(File.Contents(DataFolder & "\fact_sales.csv"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    Typed = Table.TransformColumnTypes(PromotedHeaders, {
        {"Invoice", type text}, {"StockCode", type text}, {"Description", type text},
        {"Quantity", Int64.Type}, {"InvoiceDate", type datetime}, {"DateKey", type text},
        {"Price", type number}, {"LineAmount", type number}, {"CustomerID", Int64.Type},
        {"Country", type text}, {"IsValidSale", type logical}, {"IsReturn", type logical},
        {"IsCancellation", type logical}, {"IsNonProduct", type logical}, {"IsProductSale", type logical}
    })
in
    Typed

// --- Query 4: predictions ---
let
    Source = Csv.Document(File.Contents(DataFolder & "\predictions.csv"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    Typed = Table.TransformColumnTypes(PromotedHeaders, {
        {"snapshot_date", type date}, {"customer_id", Int64.Type},
        {"repeat_purchase_probability", type number}, {"predicted_label", Int64.Type},
        {"split", type text}, {"score_band", type text},
        {"recency_days", type number}, {"frequency", Int64.Type},
        {"monetary", type number}, {"avg_order_value", type number}, {"is_uk", Int64.Type}
    })
in
    Typed

// --- Query 5: dim_snapshots ---
let
    Source = Csv.Document(File.Contents(DataFolder & "\dim_snapshots.csv"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    Typed = Table.TransformColumnTypes(PromotedHeaders, {
        {"snapshot_date", type date}, {"split", type text},
        {"history_start", type date}, {"history_end", type date},
        {"label_start", type date}, {"label_end", type date},
        {"customers_scored", Int64.Type}, {"positive_prevalence", type number}
    })
in
    Typed

// --- Query 6: model_metrics ---
let
    Source = Csv.Document(File.Contents(DataFolder & "\model_metrics.csv"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    Typed = Table.TransformColumnTypes(PromotedHeaders, {
        {"model", type text}, {"split", type text},
        {"positive_prevalence", type number}, {"roc_auc", type number},
        {"pr_auc", type number}, {"precision", type number},
        {"recall", type number}, {"f1", type number}, {"threshold", type number}
    })
in
    Typed
