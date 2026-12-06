"""Pruebas unitarias e integración para WoE/IV, ColumnTransformer y FastAPI de Credit Scoring."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import clone

from src.api import app
from src.features import WoeGenerator, build_feature_engineering_transformer
from src.negocio import (
    compute_dynamic_lgd,
    estimate_good_loan_profit,
    evaluate_credit_policy,
    optimize_ifrs9_threshold,
)


def test_ifrs9_cost_engine_and_stress_test() -> None:
    df = pd.DataFrame([_sample_application(800), _sample_application(350)])
    y = [0, 1]
    pds = [0.05, 0.90]
    ead = df["loan_amount"].to_numpy()
    lgd_base = compute_dynamic_lgd(df, stress=False)
    lgd_stress = compute_dynamic_lgd(df, stress=True)
    assert (lgd_stress >= lgd_base).all()

    profit = estimate_good_loan_profit(df)
    tau, curve = optimize_ifrs9_threshold(y, pds, ead, lgd_base, profit)
    assert 0.05 <= tau <= 0.95
    assert not curve.empty

    kpis = evaluate_credit_policy(y, pds, ead, lgd_base, profit, threshold=tau)
    assert kpis["default_loss_avoided_pct"] == 100.0
    assert kpis["net_portfolio_profit"] > 0


def _sample_application(cibil: int = 778) -> dict:
    return {
        "no_of_dependents": 2,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 9600000.0,
        "loan_amount": 29900000.0,
        "loan_term": 12,
        "cibil_score": cibil,
        "residential_assets_value": 2400000.0,
        "commercial_assets_value": 17600000.0,
        "luxury_assets_value": 22700000.0,
        "bank_asset_value": 8000000.0,
    }


def test_woe_and_feature_engineering_cloneable_and_safe() -> None:
    df = pd.DataFrame(
        [
            _sample_application(780),
            _sample_application(350),
            _sample_application(690),
            _sample_application(410),
            _sample_application(810),
            _sample_application(390),
        ]
    )
    y = pd.Series([0, 1, 0, 1, 0, 1])

    fe = build_feature_engineering_transformer()
    X_fe = fe.fit_transform(df, y)
    assert "loan_income_ratio" in X_fe.columns
    assert "total_asset" in X_fe.columns
    assert "annual_installment_to_income" in X_fe.columns

    woe = WoeGenerator(bins=3, iv_threshold=0.0)
    woe_cloned = clone(woe)
    X_woe = woe_cloned.fit_transform(X_fe, y)
    assert X_woe.shape[0] == len(df)
    assert not X_woe.isna().any().any()
    iv_summary = woe_cloned.get_iv_summary()
    assert "iv" in iv_summary.columns


def test_api_health_and_credit_decisions() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["model_loaded"] is True

        # Solicitud con buen CIBIL vs bajo CIBIL
        resp_good = client.post("/predict", json=_sample_application(cibil=800))
        assert resp_good.status_code == 200
        data_good = resp_good.json()
        assert data_good["decision"] in ("Approved", "Rejected")
        assert 0.0 <= data_good["rejection_probability"] <= 1.0

        resp_batch = client.post(
            "/predict/batch",
            json={"applications": [_sample_application(800), _sample_application(350)]},
        )
        assert resp_batch.status_code == 200
        batch = resp_batch.json()
        assert batch["total"] == 2
        assert batch["decisions"][1]["rejection_probability"] > batch["decisions"][0]["rejection_probability"]
