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

from src.config import IFRS9_BUSINESS_CONFIG, MODELS_DIR
from src.negocio import compute_dynamic_lgd
from src.utils import load_model, setup_logger

logger = setup_logger("api")

MODEL_PATH = MODELS_DIR / "best_credit_pipeline.joblib"
FEATURES_PATH = MODELS_DIR / "selected_features.json"
POLICY_PATH = MODELS_DIR / "decision_policy.json"

_state: dict = {
    "pipeline": None,
    "selected_features": [],
    "optimal_threshold_base": 0.50,
    "optimal_threshold_stress": 0.50,
    "assumptions": IFRS9_BUSINESS_CONFIG,
}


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
    optimal_threshold_used: float
    lgd_estimated: float
    expected_loss_ifrs9: float
    risk_band: Literal["Bajo", "Medio", "Alto"]


class BatchLoanResponse(BaseModel):
    total: int
    decisions: list[LoanDecisionResponse]


def _load_artifacts(
    model_path: Path = MODEL_PATH,
    features_path: Path = FEATURES_PATH,
    policy_path: Path = POLICY_PATH,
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
    if policy_path.exists():
        with open(policy_path, "r", encoding="utf-8") as f:
            policy = json.load(f)
            _state["optimal_threshold_base"] = float(policy.get("optimal_threshold_base", 0.50))
            _state["optimal_threshold_stress"] = float(policy.get("optimal_threshold_stress", 0.50))
            _state["assumptions"] = policy.get("assumptions", IFRS9_BUSINESS_CONFIG)
    logger.info(
        "Pipeline de Credit Scoring cargado (%d features WoE, umbral IFRS 9 base=%.2f).",
        len(_state["selected_features"]),
        _state["optimal_threshold_base"],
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
        "optimal_threshold_base": _state["optimal_threshold_base"],
        "optimal_threshold_stress": _state["optimal_threshold_stress"],
        "version": app.version,
    }


def _build_decision(row_df: pd.DataFrame, prob_rejected: float) -> LoanDecisionResponse:
    tau = _state["optimal_threshold_base"]
    lgd = float(compute_dynamic_lgd(row_df, _state["assumptions"], stress=False)[0])
    ead = float(row_df["loan_amount"].iloc[0])
    el = prob_rejected * lgd * ead
    decision: Literal["Approved", "Rejected"] = "Rejected" if prob_rejected >= tau else "Approved"
    return LoanDecisionResponse(
        decision=decision,
        rejection_probability=round(prob_rejected, 4),
        approval_probability=round(1.0 - prob_rejected, 4),
        optimal_threshold_used=round(tau, 4),
        lgd_estimated=round(lgd, 4),
        expected_loss_ifrs9=round(el, 2),
        risk_band=_risk_band(prob_rejected),
    )


@app.post("/predict", response_model=LoanDecisionResponse)
def predict_single(application: LoanApplicationInput) -> LoanDecisionResponse:
    if _state["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline no cargado. Ejecuta el servicio trainer o 'python -m src.entrenar'.",
        )
    df_in = pd.DataFrame([application.model_dump()])
    prob_rejected = float(_state["pipeline"].predict_proba(df_in)[0, 1])
    return _build_decision(df_in, prob_rejected)


@app.post("/predict/batch", response_model=BatchLoanResponse)
def predict_batch(payload: BatchLoanRequest) -> BatchLoanResponse:
    if _state["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline no cargado. Ejecuta el servicio trainer o 'python -m src.entrenar'.",
        )
    records = [a.model_dump() for a in payload.applications]
    df_in = pd.DataFrame(records)
    probs = _state["pipeline"].predict_proba(df_in)[:, 1]
    decisions = [
        _build_decision(df_in.iloc[[i]], float(p))
        for i, p in enumerate(probs)
    ]
    return BatchLoanResponse(total=len(decisions), decisions=decisions)
