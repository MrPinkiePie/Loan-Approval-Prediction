"""Configuración centralizada del proyecto Loan Approval Prediction (Credit Scoring)."""

from pathlib import Path

# Rutas principales (Cookiecutter Data Science)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_FILE = RAW_DATA_DIR / "loan_approval_dataset.csv"
PROCESSED_TRAIN_FILE = PROCESSED_DATA_DIR / "train_clean.csv"
PROCESSED_TEST_FILE = PROCESSED_DATA_DIR / "test_clean.csv"

# Columnas del dataset
ID_COL = "loan_id"
TARGET_COL = "loan_status"
TARGET_MAP = {"Approved": 0, "Rejected": 1}

ASSET_COLS = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

CATEGORICAL_COLS = ["education", "self_employed"]
NUMERIC_COLS = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    *ASSET_COLS,
]

# Reproducibilidad y partición
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Configuración WoE / IV
WOE_CONFIG = {
    "bins": 10,
    "iv_threshold": 0.005,
    "smoothing": 0.0001,
}

# Configuración Boruta
BORUTA_CONFIG = {
    "n_estimators": "auto",
    "max_iter": 100,
    "alpha": 0.05,
    "perc": 100,
    "rf_max_depth": 6,
    "include_tentative": True,
    "random_state": RANDOM_STATE,
}

# Configuración Optuna
OPTUNA_CONFIG = {
    "n_trials": 35,
    "cv_folds": CV_FOLDS,
    "scoring_metric": "f1",
    "random_state": RANDOM_STATE,
}

MODEL_CANDIDATES = ["logistic_regression", "xgboost"]
