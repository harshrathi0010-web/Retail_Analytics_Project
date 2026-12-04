"""Streamlit entry point for Retail Customer Analytics & Repeat Purchase Prediction."""

import streamlit as st

st.set_page_config(
    page_title="Retail Customer Analytics & Repeat Predictor",
    page_icon=":material/analytics:",
    layout="wide",
)

if "decision_threshold" not in st.session_state:
    st.session_state.decision_threshold = 0.36

pages = [
    st.Page(
        "app_pages/repeat_predictor.py",
        title="Repeat predictor",
        icon=":material/psychology:",
        default=True,
    ),
    st.Page(
        "app_pages/sales_overview.py",
        title="Sales overview",
        icon=":material/bar_chart:",
    ),
    st.Page(
        "app_pages/customer_behavior.py",
        title="Customer behavior",
        icon=":material/group:",
    ),
    st.Page(
        "app_pages/model_and_audit.py",
        title="Model & quality audit",
        icon=":material/verified:",
    ),
]

current_page = st.navigation(pages, position="top")

st.title(current_page.title, icon=current_page.icon)
st.caption(
    "UCI Online Retail II (Dec 2009 – Dec 2011) | Source currency: GBP (£) | "
    "Leakage-safe 180-day feature / 90-day prediction pipeline"
)

current_page.run()
