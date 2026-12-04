"""End-to-end deterministic runner for cleaning, ML training, evaluation, and BI exports."""

from __future__ import annotations

import json

from src.build_labels import build_temporal_splits
from src.clean_data import run_cleaning
from src.evaluate_model import evaluate_all_models
from src.export_predictions import export_all_reporting_datasets
from src.train_model import train_and_select_models


def main() -> None:
    """Execute the full retail analytics & ML pipeline."""
    print("[1/5] Loading and cleaning transactions...")
    cleaned_df, audit = run_cleaning()
    print(
        f"      Dedup rows: {audit['deduplicated_rows']:,} | "
        f"Valid sales: {audit['valid_sale_rows']:,} | "
        f"Gross Sales GBP: {audit['gross_sales_gbp']:,.2f}"
    )

    print("[2/5] Building leakage-safe 180d/90d temporal snapshots...")
    snapshot_df, split_summary = build_temporal_splits(cleaned_df)
    for sp, stats in split_summary["splits"].items():
        print(
            f"      {sp:10s}: {stats['rows']:5d} rows | "
            f"prevalence={stats['positive_prevalence']:.3f}"
        )

    print("[3/5] Training baselines and ML models on train split...")
    training_artifacts = train_and_select_models(snapshot_df)
    print(
        f"      Best model (by validation ROC-AUC): {training_artifacts['best_model_name']} | "
        f"val-tuned threshold={training_artifacts['optimal_threshold']:.2f}"
    )

    print("[4/5] Evaluating on strictly future test snapshot...")
    eval_summary = evaluate_all_models(snapshot_df, training_artifacts, split_summary)
    print("      Test metrics (t=0.50):", json.dumps(eval_summary["test_metrics_at_0_50"]))
    print(
        f"      Test metrics (t={training_artifacts['optimal_threshold']:.2f}):",
        json.dumps(eval_summary["test_metrics_at_tuned_threshold"]),
    )

    print("[5/5] Exporting Power BI & Streamlit reporting datasets...")
    exports = export_all_reporting_datasets(
        cleaned_df=cleaned_df,
        snapshot_dataset=snapshot_df,
        best_model=training_artifacts["best_model"],
        threshold=training_artifacts["optimal_threshold"],
    )
    for key, path in exports.items():
        print(f"      Exported {key:20s} -> {path}")

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
