"""Utilidades generales de carga, limpieza inicial, logging y persistencia."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    FIGURES_DIR,
    ID_COL,
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_FILE,
    REPORTS_DIR,
    TARGET_COL,
    TARGET_MAP,
)


def setup_logger(name: str = "loan_scoring") -> logging.Logger:
    """Configura un logger estándar con formato legible."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def ensure_directories() -> None:
    """Asegura que existan los directorios de salida."""
    for path in (
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def load_and_clean_raw_data(filepath: Path | str = RAW_DATA_FILE) -> pd.DataFrame:
    """Carga el CSV crudo y aplica la limpieza estructural original.

    - Elimina espacios en blanco en nombres de columnas y valores de texto.
    - Mapea `loan_status` a binario (`Approved` -> 0, `Rejected` -> 1).
    - Elimina `loan_id`.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset en: {path}. "
            "Coloca 'loan_approval_dataset.csv' en data/raw/."
        )
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    if TARGET_COL in df.columns and df[TARGET_COL].dtype != int:
        df[TARGET_COL] = df[TARGET_COL].map(TARGET_MAP).astype(int)

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    return df


def save_json(data: dict[str, Any] | list[Any], filepath: Path | str) -> None:
    """Guarda un diccionario o lista en formato JSON."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_model(model: Any, filepath: Path | str) -> None:
    """Serializa un pipeline/modelo con joblib."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(filepath: Path | str) -> Any:
    """Carga un pipeline/modelo serializado con joblib."""
    return joblib.load(filepath)
