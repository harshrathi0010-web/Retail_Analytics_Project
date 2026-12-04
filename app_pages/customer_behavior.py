"""Customer behavior and RFM segmentation page reconciling with Power BI Page 2."""

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import load_customers

cust_df = load_customers()
active_cust = cust_df[cust_df["LifetimeOrders"] > 0].copy()

all_segments = [
    "Champions",
    "Loyal Customers",
    "Recent Customers",
    "Promising",
    "Can't Lose Them",
    "At Risk",
    "Hibernating",
]
available_segments = [s for s in all_segments if s in active_cust["RFM_Segment"].unique()]

with st.sidebar:
    st.header("Customer filters", icon=":material/filter_list:")
    selected_segments = st.multiselect(
        "RFM segments",
        options=available_segments,
        default=available_segments,
    )
    region_filter = st.segmented_control(
        "Customer region",
        options=["All", "United Kingdom", "International"],
        default="All",
    )

filtered = active_cust[active_cust["RFM_Segment"].isin(selected_segments)]
if region_filter == "United Kingdom":
    filtered = filtered[filtered["Country"] == "United Kingdom"]
elif region_filter == "International":
    filtered = filtered[filtered["Country"] != "United Kingdom"]

total_active = len(filtered)
repeat_count = int(filtered["IsRepeatCustomer"].sum())
repeat_rate = (repeat_count / total_active * 100.0) if total_active else 0.0
median_recency = float(filtered["RFM_RecencyDays"].median()) if total_active else 0.0
median_spend = float(filtered["LifetimeGrossSales"].median()) if total_active else 0.0
total_net = float(filtered["LifetimeNetSales"].sum())

with st.container(horizontal=True):
    st.metric("Active identified customers", f"{total_active:,}", border=True)
    st.metric("Repeat customers (2+ orders)", f"{repeat_count:,}", f"{repeat_rate:.1f}% repeat rate", border=True)
    st.metric("Median recency", f"{median_recency:.0f} days", border=True)
    st.metric("Median lifetime spend", f"£{median_spend:,.2f}", border=True)
    st.metric("Segment net revenue", f"£{total_net:,.0f}", border=True)

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("RFM segment breakdown")
        seg_agg = (
            filtered.groupby("RFM_Segment", as_index=False)
            .agg(
                Customers=("CustomerID", "count"),
                GrossSales=("LifetimeGrossSales", "sum"),
                AvgOrders=("LifetimeOrders", "mean"),
            )
            .sort_values("GrossSales", ascending=False)
        )
        seg_metric = st.segmented_control(
            "Segment metric",
            options=["GrossSales", "Customers"],
            default="GrossSales",
            label_visibility="collapsed",
        )
        seg_chart = (
            alt.Chart(seg_agg)
            .mark_bar()
            .encode(
                x=alt.X(f"{seg_metric or 'GrossSales'}:Q", title="Gross sales (GBP)" if seg_metric == "GrossSales" else "Customers"),
                y=alt.Y("RFM_Segment:N", sort="-x", title=None),
                color=alt.Color("RFM_Segment:N", legend=None),
                tooltip=[
                    alt.Tooltip("RFM_Segment:N", title="Segment"),
                    alt.Tooltip("Customers:Q", format=","),
                    alt.Tooltip("GrossSales:Q", title="Gross sales (£)", format=",.2f"),
                    alt.Tooltip("AvgOrders:Q", title="Avg orders", format=".2f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(seg_chart, width="stretch")

with col2:
    with st.container(border=True):
        st.subheader("One-time vs. repeat buyer value")
        cohort_agg = (
            filtered.assign(BuyerType=filtered["IsRepeatCustomer"].map({True: "Repeat (2+ orders)", False: "One-time (1 order)"}))
            .groupby("BuyerType", as_index=False)
            .agg(
                Customers=("CustomerID", "count"),
                TotalSpend=("LifetimeGrossSales", "sum"),
                AvgSpend=("LifetimeGrossSales", "mean"),
            )
        )
        cohort_chart = (
            alt.Chart(cohort_agg)
            .mark_bar()
            .encode(
                x=alt.X("BuyerType:N", title=None),
                y=alt.Y("TotalSpend:Q", title="Total gross sales (GBP)"),
                color=alt.Color("BuyerType:N", legend=None),
                tooltip=[
                    alt.Tooltip("BuyerType:N", title="Group"),
                    alt.Tooltip("Customers:Q", format=","),
                    alt.Tooltip("TotalSpend:Q", title="Total spend (£)", format=",.2f"),
                    alt.Tooltip("AvgSpend:Q", title="Avg spend (£)", format=",.2f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(cohort_chart, width="stretch")

with st.container(border=True):
    st.subheader("Customer RFM table")
    search_cid = st.text_input("Filter by Customer ID (optional)", placeholder="e.g. 14646")
    display_df = filtered.copy()
    if search_cid.strip():
        display_df = display_df[display_df["CustomerID"].astype(str).str.contains(search_cid.strip())]

    display_df = display_df.sort_values("LifetimeGrossSales", ascending=False).head(500)
    st.dataframe(
        display_df[
            [
                "CustomerID",
                "Country",
                "RFM_Segment",
                "RFM_Score",
                "RFM_RecencyDays",
                "LifetimeOrders",
                "LifetimeGrossSales",
                "LifetimeReturnsValue",
                "LifetimeNetSales",
                "IsRepeatCustomer",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "CustomerID": st.column_config.NumberColumn("Customer ID", format="%d"),
            "RFM_RecencyDays": st.column_config.NumberColumn("Recency (days)", format="%d"),
            "LifetimeOrders": st.column_config.NumberColumn("Orders", format="%d"),
            "LifetimeGrossSales": st.column_config.NumberColumn("Gross sales (£)", format="£%.2f"),
            "LifetimeReturnsValue": st.column_config.NumberColumn("Returns (£)", format="£%.2f"),
            "LifetimeNetSales": st.column_config.NumberColumn("Net sales (£)", format="£%.2f"),
            "IsRepeatCustomer": st.column_config.CheckboxColumn("Repeat buyer"),
        },
    )
