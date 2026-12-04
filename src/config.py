"""Central configuration for paths, business rules, and ML snapshot windows."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_data"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"
REPORT_DATA_DIR = DATA_DIR / "report_data"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_QUALITY_DIR = REPORTS_DIR / "data_quality"
MODEL_EVAL_DIR = REPORTS_DIR / "model_evaluation"
FIGURES_DIR = REPORTS_DIR / "figures"
POWERBI_DIR = PROJECT_ROOT / "POWER_BI"

RAW_EXCEL_FILES = [
    ("Year 2009-2010", RAW_DATA_DIR / "sheet1.xlsx"),
    ("Year 2010-2011", RAW_DATA_DIR / "sheet 2.xlsx"),
]
RAW_COMBINED_CSV = DATA_DIR / "retail_data.csv"

# ML temporal configuration (BRD Section 10)
HISTORY_DAYS = 180
LABEL_DAYS = 90
RANDOM_STATE = 42

# Strictly time-ordered snapshots covering 2009-12-01 to 2011-12-09:
# Each snapshot uses [T - 180d, T) for features and [T, T + 90d) for target.
# Train labels finish by 2011-05-30 (before validation snapshot 2011-06-01).
# Validation labels finish by 2011-08-30 (before test snapshot 2011-09-09).
# Test labels span 2011-09-09 to 2011-12-08 (completely within 2011-12-09 max date).
TRAIN_SNAPSHOTS = [
    "2010-06-01",
    "2010-09-01",
    "2010-12-01",
    "2011-03-01",
]
VAL_SNAPSHOT = "2011-06-01"
TEST_SNAPSHOT = "2011-09-09"

# Feature columns produced by build_features.py
FEATURE_COLUMNS = [
    "recency_days",
    "tenure_days",
    "purchase_span_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "max_order_value",
    "avg_items_per_order",
    "n_unique_products",
    "avg_unit_price",
    "avg_days_between_orders",
    "orders_last_30d",
    "spend_last_30d",
    "orders_last_90d",
    "spend_last_90d",
    "return_events_180d",
    "is_uk",
]

SKEWED_POSITIVE_FEATURES = [
    "frequency",
    "monetary",
    "avg_order_value",
    "max_order_value",
    "avg_items_per_order",
    "n_unique_products",
    "avg_unit_price",
    "orders_last_30d",
    "spend_last_30d",
    "orders_last_90d",
    "spend_last_90d",
    "return_events_180d",
]


def ensure_directories() -> None:
    """Create all output directories if they do not exist."""
    for directory in (
        PROCESSED_DATA_DIR,
        REPORT_DATA_DIR,
        MODELS_DIR,
        DATA_QUALITY_DIR,
        MODEL_EVAL_DIR,
        FIGURES_DIR,
        POWERBI_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
