"""Sales overview page reconciling with Power BI Page 1."""

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import load_transactions

df = load_transactions()

min_date = df["InvoiceDate"].min().date()
max_date = df["InvoiceDate"].max().date()
countries = sorted(df["Country"].dropna().unique().tolist())

with st.sidebar:
    st.header("Sales filters", icon=":material/filter_list:")
    date_range = st.date_input(
        "Invoice date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    sale_scope = st.segmented_control(
        "Line item scope",
        options=["All valid sales", "Product-only sales"],
        default="All valid sales",
    )
    selected_countries = st.multiselect(
        "Countries (empty = all)",
        options=countries,
        default=[],
        placeholder="All 43 countries",
    )
    include_guest_rows = st.toggle(
        "Include missing CustomerID rows",
        value=True,
        help="Per BRD: missing CustomerID rows are retained in aggregate sales totals but excluded from customer-level ML.",
    )

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_ts = pd.Timestamp(date_range[0])
    end_ts = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
else:
    start_ts = pd.Timestamp(min_date)
    end_ts = pd.Timestamp(max_date) + pd.Timedelta(days=1)

mask = (df["InvoiceDate"] >= start_ts) & (df["InvoiceDate"] < end_ts)
if selected_countries:
    mask &= df["Country"].isin(selected_countries)
if not include_guest_rows:
    mask &= df["CustomerID"].notna()

filtered = df[mask]

sale_flag = "IsValidSale" if sale_scope != "Product-only sales" else "IsProductSale"
valid_df = filtered[filtered[sale_flag]]
returns_df = filtered[filtered["IsReturn"]]

gross_sales = float(valid_df["LineAmount"].sum())
returns_val = float(returns_df["LineAmount"].sum())
net_sales = gross_sales + returns_val
orders_count = int(valid_df["Invoice"].nunique())
active_customers = int(valid_df["CustomerID"].dropna().nunique())
aov = gross_sales / orders_count if orders_count else 0.0

monthly = (
    valid_df.groupby("YearMonth", as_index=False)
    .agg(
        GrossSales=("LineAmount", "sum"),
        Orders=("Invoice", "nunique"),
        ActiveCustomers=("CustomerID", "nunique"),
    )
    .sort_values("YearMonth")
)

with st.container(horizontal=True):
    st.metric(
        "Gross sales",
        f"£{gross_sales:,.0f}",
        border=True,
        chart_data=monthly["GrossSales"].round(0).tolist(),
        chart_type="line",
    )
    st.metric(
        "Returns & cancellations",
        f"£{returns_val:,.0f}",
        border=True,
    )
    st.metric(
        "Net sales",
        f"£{net_sales:,.0f}",
        border=True,
    )
    st.metric(
        "Valid orders",
        f"{orders_count:,}",
        border=True,
        chart_data=monthly["Orders"].tolist(),
        chart_type="bar",
    )
    st.metric(
        "Active customers",
        f"{active_customers:,}",
        border=True,
    )
    st.metric(
        "Avg order value",
        f"£{aov:,.2f}",
        border=True,
    )

with st.container(border=True):
    st.subheader("Monthly revenue and order volume trend")
    metric_view = st.segmented_control(
        "Trend metric",
        options=["GrossSales", "Orders", "ActiveCustomers"],
        default="GrossSales",
        label_visibility="collapsed",
    )
    y_title = {
        "GrossSales": "Gross sales (GBP)",
        "Orders": "Valid orders",
        "ActiveCustomers": "Active customers",
    }[metric_view or "GrossSales"]

    trend_chart = (
        alt.Chart(monthly)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("YearMonth:N", title="Month", sort=None),
            y=alt.Y(f"{metric_view or 'GrossSales'}:Q", title=y_title),
            tooltip=[
                alt.Tooltip("YearMonth:N", title="Month"),
                alt.Tooltip("GrossSales:Q", title="Gross sales (£)", format=",.2f"),
                alt.Tooltip("Orders:Q", title="Orders", format=","),
                alt.Tooltip("ActiveCustomers:Q", title="Active customers", format=","),
            ],
        )
        .properties(height=320)
    )
    st.altair_chart(trend_chart, width="stretch")

col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        st.subheader("Top countries by revenue")
        exclude_uk = st.toggle("Exclude United Kingdom (view international)", value=False)
        country_agg = (
            valid_df.groupby("Country", as_index=False)
            .agg(
                Revenue=("LineAmount", "sum"),
                Orders=("Invoice", "nunique"),
                Units=("Quantity", "sum"),
            )
            .sort_values("Revenue", ascending=False)
        )
        if exclude_uk:
            country_agg = country_agg[country_agg["Country"] != "United Kingdom"]
        top_countries = country_agg.head(12)

        country_chart = (
            alt.Chart(top_countries)
            .mark_bar()
            .encode(
                x=alt.X("Revenue:Q", title="Gross sales (GBP)"),
                y=alt.Y("Country:N", sort="-x", title=None),
                tooltip=[
                    alt.Tooltip("Country:N"),
                    alt.Tooltip("Revenue:Q", title="Gross sales (£)", format=",.2f"),
                    alt.Tooltip("Orders:Q", format=","),
                    alt.Tooltip("Units:Q", format=","),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(country_chart, width="stretch")

with col_right:
    with st.container(border=True):
        st.subheader("Top products: revenue vs. unit volume")
        rank_by = st.segmented_control(
            "Rank products by",
            options=["Revenue", "Units"],
            default="Revenue",
            label_visibility="collapsed",
        )
        prod_df = valid_df[valid_df["IsProductSale"]] if sale_scope == "All valid sales" else valid_df
        prod_agg = (
            prod_df.groupby(["StockCode", "Description"], as_index=False)
            .agg(
                Revenue=("LineAmount", "sum"),
                Units=("Quantity", "sum"),
                Orders=("Invoice", "nunique"),
            )
            .sort_values(rank_by or "Revenue", ascending=False)
            .head(12)
        )
        prod_agg["ProductLabel"] = prod_agg["Description"].fillna(prod_agg["StockCode"]).str.slice(0, 32)

        prod_chart = (
            alt.Chart(prod_agg)
            .mark_bar(color="#1a7f37")
            .encode(
                x=alt.X(f"{rank_by or 'Revenue'}:Q", title="Gross sales (GBP)" if rank_by == "Revenue" else "Units sold"),
                y=alt.Y("ProductLabel:N", sort="-x", title=None),
                tooltip=[
                    alt.Tooltip("StockCode:N"),
                    alt.Tooltip("Description:N"),
                    alt.Tooltip("Revenue:Q", title="Revenue (£)", format=",.2f"),
                    alt.Tooltip("Units:Q", format=","),
                    alt.Tooltip("Orders:Q", format=","),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(prod_chart, width="stretch")
