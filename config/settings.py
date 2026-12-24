"""Configuration and shared constants for the Customer Churn & Retention Intelligence Platform."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEANED_DATA_PATH = PROCESSED_DIR / "telco_churn_cleaned.csv"
SCORED_DATA_PATH = PROCESSED_DIR / "telco_churn_scored.csv"
DATA_QUALITY_REPORT_PATH = PROCESSED_DIR / "data_quality_report.json"
SQLITE_DB_PATH = PROCESSED_DIR / "churn_intelligence.db"

# SQL paths
SQL_DIR = BASE_DIR / "sql"
SCHEMA_SQL_PATH = SQL_DIR / "schema.sql"
QUERIES_SQL_PATH = SQL_DIR / "queries.sql"

# Model paths
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
ALL_MODELS_METRICS_PATH = MODELS_DIR / "all_models_metrics.json"
MODEL_ARTIFACTS_PATH = MODELS_DIR / "model_artifacts.json"
SEGMENTATION_MODEL_PATH = MODELS_DIR / "segmentation_model.joblib"
SEGMENTATION_SUMMARY_PATH = MODELS_DIR / "segmentation_summary.json"
EXPLAINABILITY_PATH = MODELS_DIR / "explainability_summary.json"

# Reports & Exports paths
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXPORTS_DIR = BASE_DIR / "exports"
SCREENSHOTS_DIR = BASE_DIR / "assets" / "screenshots"

# Dataset provenance
DATASET_NAME = "IBM Telco Customer Churn (WA_Fn-UseC_-Telco-Customer-Churn)"
DATASET_SOURCE_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
DATASET_MIRROR_URL = (
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/"
    "master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Operational risk thresholds (configurable in dashboard)
DEFAULT_LOW_RISK_THRESHOLD = 0.35
DEFAULT_HIGH_RISK_THRESHOLD = 0.65

# Random state for reproducibility
RANDOM_STATE = 42

# Service addon columns used for feature engineering
ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Design system palette (modern SaaS BI theme - light clean canvas, slate/indigo/coral/teal)
PALETTE = {
    "primary": "#2563EB",       # Royal Blue
    "primary_dark": "#1E40AF",  # Deep Blue
    "primary_light": "#DBEAFE", # Soft Blue
    "slate_900": "#0F172A",     # Ink text
    "slate_700": "#334155",     # Secondary text
    "slate_500": "#64748B",     # Muted text
    "slate_300": "#CBD5E1",     # Borders
    "slate_100": "#F1F5F9",     # Subtle bg
    "bg": "#F8FAFC",            # Canvas bg
    "card": "#FFFFFF",          # Card bg
    "churn": "#DC2626",         # Red - Churned / High Risk
    "churn_light": "#FEE2E2",
    "warning": "#D97706",       # Amber - Medium Risk
    "warning_light": "#FEF3C7",
    "retained": "#059669",      # Emerald - Retained / Low Risk
    "retained_light": "#D1FAE5",
    "accent": "#7C3AED",        # Violet
    "teal": "#0D9488",          # Teal
}

# Expected raw schema
EXPECTED_RAW_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

# Editable / model feature lists
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

NUMERIC_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "num_addon_services", "has_security_or_support", "has_streaming",
    "auto_pay_flag", "avg_monthly_spend",
]
