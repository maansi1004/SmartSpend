"""
SmartSpend - Configuration Module
Defines global application settings, paths, categories, and styling constants.
"""

import os
import sys
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent

# Where user data lives. Running from source: inside the project folder (as before).
# Running as a packaged .exe (PyInstaller): the user's own app-data folder, so data
# survives app updates and the app works even when installed in a read-only location.
if getattr(sys, "frozen", False):
    USER_DIR = Path(os.environ.get("APPDATA", Path.home())) / "SmartSpend"
else:
    USER_DIR = BASE_DIR
DATA_DIR = USER_DIR / "data"
MODELS_DIR = USER_DIR / "models"
REPORTS_DIR = USER_DIR / "reports"

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Database
DB_PATH = DATA_DIR / "smartspend.db"

# Currency Settings
DEFAULT_CURRENCY_SYMBOL = "₹"
DEFAULT_CURRENCY_CODE = "INR"
SUPPORTED_CURRENCIES = {
    "INR": "₹",
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CAD": "CA$",
    "AUD": "AU$",
}

# Application Metadata
APP_NAME = "SmartSpend"
APP_VERSION = "1.0.0"
APP_SUBTITLE = "AI-Powered Personal Expense Tracker"

# Default Categories with distinct UI color representations
DEFAULT_CATEGORIES = [
    {"name": "Food & Dining", "icon": "🍔", "color": "#FF7043", "is_income": 0},
    {"name": "Groceries", "icon": "🛒", "color": "#42A5F5", "is_income": 0},
    {"name": "Transportation", "icon": "🚗", "color": "#FFA726", "is_income": 0},
    {"name": "Housing & Rent", "icon": "🏠", "color": "#AB47BC", "is_income": 0},
    {"name": "Utilities & Bills", "icon": "💡", "color": "#26A69A", "is_income": 0},
    {"name": "Entertainment", "icon": "🎬", "color": "#EC407A", "is_income": 0},
    {"name": "Shopping", "icon": "🛍️", "color": "#7E57C2", "is_income": 0},
    {"name": "Healthcare", "icon": "💊", "color": "#EF5350", "is_income": 0},
    {"name": "Personal Care", "icon": "✂️", "color": "#26C6DA", "is_income": 0},
    {"name": "Education", "icon": "📚", "color": "#8D6E63", "is_income": 0},
    {"name": "Investments", "icon": "📈", "color": "#66BB6A", "is_income": 0},
    {"name": "Other Expense", "icon": "📦", "color": "#78909C", "is_income": 0},
    {"name": "Salary / Income", "icon": "💰", "color": "#4CAF50", "is_income": 1},
]

# Payment Methods
PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Cash", "Net Banking", "Other"]

# Machine Learning & Analytics Parameters
ML_CONFIG = {
    # Category Prediction
    "category_model_path": MODELS_DIR / "category_classifier.joblib",
    "min_category_training_samples": 10,
    "suggestion_min_confidence": 60.0,  # show a category suggestion only above this (chosen on CV)
    
    # Anomaly Detection (values tuned on a validation seed by `python -m ml.evaluate`)
    "anomaly_model_path": MODELS_DIR / "anomaly_detector.joblib",
    "robust_z_threshold": 4.0,         # robust z-score that alone marks an anomaly
    "robust_z_with_ml_support": 1.5,   # lower bar when Isolation Forest also says "outlier"
    "min_anomaly_excess": 300.0,       # ignore overspends smaller than this (currency units)
    "min_anomaly_ratio": 1.75,         # ...or smaller than 1.75x the typical amount
    "min_merchant_history": 4,         # transactions needed to use a merchant-level baseline
    "min_category_history": 5,         # transactions needed to use a category-level baseline
    "mad_floor_merchant": 0.10,        # minimum spread (log scale) so fixed-price merchants are not hypersensitive
    "mad_floor_category": 0.20,
    "mad_floor_global": 0.30,

    # Merchant clustering (DBSCAN) and weekly spending patterns (K-Means)
    "merchant_cluster_eps": 0.3,       # max cosine distance to count as the same merchant (validated)
    "pattern_min_weeks": 8,            # full weeks of history needed before clustering weeks
    "pattern_k_range": (2, 5),         # candidate numbers of week types; chosen by silhouette
    "pattern_min_silhouette": 0.25,    # below this, weeks have no real structure -> show nothing

    # Spending Forecasting
    "min_forecast_days_required": 14,
    "min_forecast_span_weeks": 2,
    "min_forecast_transactions": 20,
    "forecast_window_days": 56,        # trailing history used for the day-of-week profile
    "forecast_shrinkage_days": 4.0,    # pulls sparse weekday averages toward the overall mean
    "forecast_simulations": 2000,      # bootstrap runs for the P10-P90 range
    "forecast_bootstrap": "day+level", # "day", "day+level", "week" or "week+level" (chosen on validation)
}

# UI Theme & Colors
THEME_CONFIG = {
    "appearance_mode": "dark",  # "dark" or "light"
    "color_theme": "blue",
    "colors": {
        "primary": "#3B82F6",
        "primary_hover": "#2563EB",
        "secondary": "#64748B",
        "accent": "#10B981",
        "danger": "#EF4444",
        "warning": "#F59E0B",
        "success": "#10B981",
        "info": "#06B6D4",
        "card_bg_dark": "#1E293B",
        "card_bg_light": "#FFFFFF",
        "sidebar_dark": "#0F172A",
        "sidebar_light": "#F8FAFC",
        "text_dark": "#F8FAFC",
        "text_muted": "#94A3B8",
        "border_dark": "#334155",
        "demo_banner_bg": "#D97706",
    }
}
