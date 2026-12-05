"""Servicio REST de inferencia para Credit Scoring (FastAPI + Pipeline WoE/Boruta).

El pipeline serializado (`models/best_credit_pipeline.joblib`) encapsula de forma
nativa `ColumnTransformer` (RatioGenerator, TotalAssetsGenerator, CreditRatiosGenerator),
`WoeGenerator`, `ColumnSelector` (Boruta) y el clasificador ganador, garantizando cero
discrepancia entre entrenamiento y producción.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODELS_DIR
from src.utils import load_model, setup_logger

logger = setup_logger("api")

MODEL_PATH = MODELS_DIR / "best_credit_pipeline.joblib"
FEATURES_PATH = MODELS_DIR / "selected_features.json"

_state: dict = {"pipeline": None, "selected_features": []}


class LoanApplicationInput(BaseModel):
    """Solicitud de crédito cruda (mismas columnas que el dataset original)."""

    no_of_dependents: int = Field(..., ge=0, le=20, examples=[2])
    education: Literal["Graduate", "Not Graduate"] = Field(..., examples=["Graduate"])
    self_employed: Literal["Yes", "No"] = Field(..., examples=["No"])
    income_annum: float = Field(..., gt=0, examples=[9600000.0])
    loan_amount: float = Field(..., gt=0, examples=[29900000.0])
    loan_term: int = Field(..., ge=1, le=40, examples=[12])
    cibil_score: int = Field(..., ge=300, le=900, examples=[778])
    residential_assets_value: float = Field(..., examples=[2400000.0])
    commercial_assets_value: float = Field(..., ge=0, examples=[17600000.0])
    luxury_assets_value: float = Field(..., ge=0, examples=[22700000.0])
    bank_asset_value: float = Field(..., ge=0, examples=[8000000.0])


class BatchLoanRequest(BaseModel):
    applications: list[LoanApplicationInput] = Field(..., min_length=1, max_length=1000)


class LoanDecisionResponse(BaseModel):
    decision: Literal["Approved", "Rejected"]
    rejection_probability: float
    approval_probability: float
    risk_band: Literal["Bajo", "Medio", "Alto"]


class BatchLoanResponse(BaseModel):
    total: int
    decisions: list[LoanDecisionResponse]


def _load_artifacts(
    model_path: Path = MODEL_PATH, features_path: Path = FEATURES_PATH
) -> None:
    if not model_path.exists():
        logger.warning(
            "Pipeline no encontrado en %s. Ejecuta 'python -m src.entrenar'.",
            model_path,
        )
        return
    _state["pipeline"] = load_model(model_path)
    if features_path.exists():
        with open(features_path, "r", encoding="utf-8") as f:
            _state["selected_features"] = json.load(f).get("selected_features", [])
    logger.info(
        "Pipeline de Credit Scoring cargado (%d features WoE seleccionadas por Boruta).",
        len(_state["selected_features"]),
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="Loan Approval Credit Scoring API",
    description="API MLOps de Credit Scoring con WoE/IV, Boruta, Optuna y Scikit-Learn Pipeline.",
    version="2.0.0",
    lifespan=lifespan,
)


def _risk_band(rejection_prob: float) -> Literal["Bajo", "Medio", "Alto"]:
    if rejection_prob >= 0.70:
        return "Alto"
    if rejection_prob >= 0.35:
        return "Medio"
    return "Bajo"


@app.get("/health")
def health_check() -> dict:
    loaded = _state["pipeline"] is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "selected_features": _state["selected_features"],
        "version": app.version,
    }


@app.post("/predict", response_model=LoanDecisionResponse)
def predict_single(application: LoanApplicationInput) -> LoanDecisionResponse:
    if _state["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline no cargado. Ejecuta el servicio trainer o 'python -m src.entrenar'.",
        )
    df_in = pd.DataFrame([application.model_dump()])
    prob_rejected = float(_state["pipeline"].predict_proba(df_in)[0, 1])
    decision: Literal["Approved", "Rejected"] = "Rejected" if prob_rejected >= 0.5 else "Approved"
    return LoanDecisionResponse(
        decision=decision,
        rejection_probability=round(prob_rejected, 4),
        approval_probability=round(1.0 - prob_rejected, 4),
        risk_band=_risk_band(prob_rejected),
    )


@app.post("/predict/batch", response_model=BatchLoanResponse)
def predict_batch(payload: BatchLoanRequest) -> BatchLoanResponse:
    if _state["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline no cargado. Ejecuta el servicio trainer o 'python -m src.entrenar'.",
        )
    df_in = pd.DataFrame([a.model_dump() for a in payload.applications])
    probs = _state["pipeline"].predict_proba(df_in)[:, 1]
    decisions = [
        LoanDecisionResponse(
            decision="Rejected" if float(p) >= 0.5 else "Approved",
            rejection_probability=round(float(p), 4),
            approval_probability=round(1.0 - float(p), 4),
            risk_band=_risk_band(float(p)),
        )
        for p in probs
    ]
    return BatchLoanResponse(total=len(decisions), decisions=decisions)
