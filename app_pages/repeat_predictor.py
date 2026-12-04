"""Interactive ML Repeat Purchase Predictor page for end users."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_utils import (
    load_customers,
    load_model_bundle,
    load_predictions,
    load_snapshots,
    recommend_action,
    score_feature_frame,
)
from src.config import FEATURE_COLUMNS

model, metadata = load_model_bundle()
preds_df = load_predictions()
snapshots_df = load_snapshots()
customers_df = load_customers()

test_snaps = snapshots_df[snapshots_df["split"] == "test"].copy()
test_scored = test_snaps.merge(
    preds_df[["customer_id", "repeat_purchase_probability", "score_band"]],
    on="customer_id",
    how="left",
).merge(
    customers_df[["CustomerID", "Country", "RFM_Segment"]],
    left_on="customer_id",
    right_on="CustomerID",
    how="left",
)

with st.sidebar:
    st.header("Prediction settings", icon=":material/tune:")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.15,
        max_value=0.85,
        value=float(st.session_state.get("decision_threshold", metadata["optimal_threshold_from_validation"])),
        step=0.02,
        help="Default 0.36 is tuned on validation (2011-06-01) to balance precision and recall.",
    )
    st.session_state.decision_threshold = threshold
    st.caption(
        f"Active model: **{metadata['best_model']}** | "
        f"Holdout snapshot: `{metadata['test_snapshot']}` (90-day prediction window)"
    )

mode = st.segmented_control(
    "Workflow",
    options=["Customer lookup", "What-if simulator", "Batch CSV scoring"],
    default="Customer lookup",
)

if mode == "Customer lookup":
    c_left, c_right = st.columns([1.2, 1.8])

    with c_left:
        with st.container(border=True):
            st.subheader("Select customer", icon=":material/search:")
            band_filter = st.pills(
                "Score band filter",
                options=["High (>=0.70)", "Medium (0.40-0.69)", "Low (<0.40)"],
                default=["High (>=0.70)", "Medium (0.40-0.69)", "Low (<0.40)"],
                selection_mode="multi",
            )
            pool = test_scored[test_scored["score_band"].isin(band_filter)] if band_filter else test_scored
            pool = pool.sort_values("repeat_purchase_probability", ascending=False)

            cid_options = pool["customer_id"].tolist()
            selected_cid = st.selectbox(
                "Customer ID (holdout snapshot 2011-09-09)",
                options=cid_options,
                format_func=lambda cid: f"Customer {cid}",
            )

    if selected_cid is not None:
        row = test_scored[test_scored["customer_id"] == selected_cid].iloc[0]
        prob = float(row["repeat_purchase_probability"])
        pred_label = int(prob >= threshold)
        band, color, action_text = recommend_action(prob)

        with c_right:
            with st.container(border=True):
                st.subheader(f"Customer {int(selected_cid)} prediction", icon=":material/analytics:")
                with st.container(horizontal=True):
                    st.metric("Repeat probability (next 90d)", f"{prob * 100:.1f}%", border=True)
                    st.metric(
                        "Predicted decision",
                        "Likely repeat (1)" if pred_label == 1 else "Unlikely (0)",
                        f"Threshold {threshold:.2f}",
                        border=True,
                    )
                    st.metric("RFM segment", str(row["RFM_Segment"]), str(row["Country"]), border=True)

                st.badge(band, color=color)
                st.markdown(action_text)

                st.caption("180-day historical feature snapshot (strictly prior to 2011-09-09)")
                feat_summary = pd.DataFrame(
                    {
                        "Feature": [
                            "Recency (days)",
                            "Orders (180d)",
                            "Total spend (180d)",
                            "Avg order value",
                            "Unique products",
                            "Orders last 90d",
                            "Orders last 30d",
                            "Return events (180d)",
                        ],
                        "Value": [
                            f"{row['recency_days']:.1f}",
                            f"{int(row['frequency'])}",
                            f"£{row['monetary']:,.2f}",
                            f"£{row['avg_order_value']:,.2f}",
                            f"{int(row['n_unique_products'])}",
                            f"{int(row['orders_last_90d'])}",
                            f"{int(row['orders_last_30d'])}",
                            f"{int(row['return_events_180d'])}",
                        ],
                    }
                )
                st.dataframe(feat_summary, width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("Scored customers overview")
        scored_view = test_scored.copy()
        scored_view["predicted_at_threshold"] = (scored_view["repeat_purchase_probability"] >= threshold).astype(int)
        n_pos = int(scored_view["predicted_at_threshold"].sum())
        st.caption(
            f"Showing top customers by repeat probability. At threshold {threshold:.2f}, "
            f"**{n_pos:,} / {len(scored_view):,}** ({n_pos/len(scored_view)*100:.1f}%) are flagged for outreach."
        )
        st.dataframe(
            scored_view[
                [
                    "customer_id",
                    "Country",
                    "RFM_Segment",
                    "repeat_purchase_probability",
                    "score_band",
                    "predicted_at_threshold",
                    "recency_days",
                    "frequency",
                    "monetary",
                ]
            ].sort_values("repeat_purchase_probability", ascending=False).head(300),
            width="stretch",
            hide_index=True,
            column_config={
                "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
                "repeat_purchase_probability": st.column_config.ProgressColumn(
                    "Repeat probability", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "predicted_at_threshold": st.column_config.CheckboxColumn("Flagged"),
                "recency_days": st.column_config.NumberColumn("Recency (d)", format="%.0f"),
                "frequency": st.column_config.NumberColumn("Orders (180d)", format="%d"),
                "monetary": st.column_config.NumberColumn("Spend 180d (£)", format="£%.2f"),
            },
        )

elif mode == "What-if simulator":
    with st.container(border=True):
        st.subheader("Simulate a customer profile", icon=":material/tune:")
        st.caption("Adjust 180-day behavioral inputs to see live ML probability predictions.")

        with st.form("what_if_form", border=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                recency_days = st.slider("Days since last order (recency)", 0, 179, 25)
                frequency = st.number_input("Orders in last 180 days", min_value=1, max_value=100, value=3)
                monetary = st.number_input("Total spend in last 180 days (£)", min_value=1.0, max_value=100000.0, value=650.0, step=25.0)
                orders_last_90d = st.number_input("Orders in last 90 days", min_value=0, max_value=100, value=2)
                orders_last_30d = st.number_input("Orders in last 30 days", min_value=0, max_value=100, value=1)
            with c2:
                tenure_days = st.slider("Days since first order in window", recency_days, 180, max(recency_days + 45, 90))
                n_unique_products = st.number_input("Unique products bought", min_value=1, max_value=500, value=24)
                avg_items_per_order = st.number_input("Average items per order", min_value=1.0, max_value=2000.0, value=85.0, step=5.0)
                avg_unit_price = st.number_input("Average item price (£)", min_value=0.1, max_value=500.0, value=3.2, step=0.2)
            with c3:
                max_order_value = st.number_input("Largest single order (£)", min_value=1.0, max_value=50000.0, value=320.0, step=10.0)
                return_events_180d = st.number_input("Return / cancellation events", min_value=0, max_value=50, value=0)
                is_uk_toggle = st.toggle("Customer located in United Kingdom", value=True)
                submitted = st.form_submit_button("Predict repeat purchase", type="primary", icon=":material/play_arrow:")

        purchase_span_days = max(0, tenure_days - recency_days)
        avg_order_value = monetary / max(1, frequency)
        avg_days_between_orders = (purchase_span_days / (frequency - 1)) if frequency > 1 else 180.0
        spend_last_90d = min(monetary, avg_order_value * min(frequency, orders_last_90d))
        spend_last_30d = min(spend_last_90d, avg_order_value * min(orders_last_90d, orders_last_30d))

        sim_row = pd.DataFrame(
            [
                {
                    "recency_days": float(recency_days),
                    "tenure_days": float(tenure_days),
                    "purchase_span_days": float(purchase_span_days),
                    "frequency": int(frequency),
                    "monetary": float(monetary),
                    "avg_order_value": float(avg_order_value),
                    "max_order_value": float(max_order_value),
                    "avg_items_per_order": float(avg_items_per_order),
                    "n_unique_products": int(n_unique_products),
                    "avg_unit_price": float(avg_unit_price),
                    "avg_days_between_orders": float(avg_days_between_orders),
                    "orders_last_30d": int(orders_last_30d),
                    "spend_last_30d": float(spend_last_30d),
                    "orders_last_90d": int(orders_last_90d),
                    "spend_last_90d": float(spend_last_90d),
                    "return_events_180d": int(return_events_180d),
                    "is_uk": int(is_uk_toggle),
                }
            ]
        )

        scored_sim = score_feature_frame(sim_row, threshold)
        sim_prob = float(scored_sim["repeat_purchase_probability"].iloc[0])
        sim_pred = int(scored_sim["predicted_label"].iloc[0])
        band, color, action_text = recommend_action(sim_prob)

        with st.container(horizontal=True):
            st.metric("Predicted repeat probability", f"{sim_prob * 100:.1f}%", border=True)
            st.metric(
                "Predicted label",
                "Repeat purchase (1)" if sim_pred == 1 else "No repeat (0)",
                f"Cutoff {threshold:.2f}",
                border=True,
            )
            st.metric("Implied avg order value", f"£{avg_order_value:,.2f}", border=True)

        st.badge(band, color=color)
        st.markdown(action_text)

        # Sensitivity curve across recency_days 0..175
        recency_grid = []
        for r in range(0, 180, 10):
            copy_row = sim_row.iloc[0].to_dict()
            copy_row["recency_days"] = float(r)
            copy_row["tenure_days"] = float(max(r, tenure_days))
            copy_row["purchase_span_days"] = float(max(0, copy_row["tenure_days"] - r))
            recency_grid.append(copy_row)
        grid_df = pd.DataFrame(recency_grid)
        grid_probs = model.predict_proba(grid_df[FEATURE_COLUMNS])[:, 1]
        grid_df["Probability"] = np.round(grid_probs, 4)

        sens_chart = (
            alt.Chart(grid_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("recency_days:Q", title="Recency (days since last order)"),
                y=alt.Y("Probability:Q", title="Predicted repeat probability", scale=alt.Scale(domain=[0, 1])),
                tooltip=[
                    alt.Tooltip("recency_days:Q", title="Recency (days)"),
                    alt.Tooltip("Probability:Q", format=".3f"),
                ],
            )
            .properties(height=240, title="How recency shifts repeat probability (holding other inputs fixed)")
        )
        st.altair_chart(sens_chart, width="stretch")

else:
    with st.container(border=True):
        st.subheader("Batch customer CSV scoring", icon=":material/upload:")
        st.caption(
            "Upload a CSV with the 17 snapshot feature columns (plus an optional `customer_id` column) "
            "to score customers in bulk."
        )
        sample_template = test_snaps[["customer_id", *FEATURE_COLUMNS]].head(20)
        st.download_button(
            "Download sample feature CSV template",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="sample_customer_features.csv",
            mime="text/csv",
            icon=":material/download:",
        )

        uploaded = st.file_uploader("Upload customer features CSV", type=["csv"])
        if uploaded is not None:
            up_df = pd.read_csv(uploaded)
            missing_cols = [c for c in FEATURE_COLUMNS if c not in up_df.columns]
            if missing_cols:
                st.error(f"Missing required feature columns: {missing_cols}")
            else:
                scored_batch = score_feature_frame(up_df, threshold)
                st.success(f"Scored {len(scored_batch):,} customers at threshold {threshold:.2f}.")
                st.dataframe(scored_batch.head(200), width="stretch", hide_index=True)
                st.download_button(
                    "Download scored predictions CSV",
                    data=scored_batch.to_csv(index=False).encode("utf-8"),
                    file_name="scored_repeat_predictions.csv",
                    mime="text/csv",
                    type="primary",
                    icon=":material/download:",
                )
