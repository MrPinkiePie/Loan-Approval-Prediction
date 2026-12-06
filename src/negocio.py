"""Motor de Decisión Económica IFRS 9 (`EL = PD × LGD × EAD`), Matriz de Costos y Stress Test.

Traduce las probabilidades de rechazo/incumplimiento (PD) a rentabilidad neta de cartera:
- EAD: monto del préstamo (`loan_amount`).
- LGD dinámica: función de la cobertura colateral (`total_asset / loan_amount`), acotada en [25%, 75%].
- Margen esperado en créditos buenos aprobados vs. pérdida realizada (`LGD × EAD`) en defaults aprobados.
- Optimización del punto de corte tau* en probabilidades out-of-fold (cero data leakage) tanto
  en escenario base como en escenario de estrés macroeconómico (-30% colaterales, +10 pp LGD).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ASSET_COLS, FIGURES_DIR, IFRS9_BUSINESS_CONFIG


def compute_dynamic_lgd(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    stress: bool = False,
) -> np.ndarray:
    """Calcula LGD dinámica en función de la cobertura colateral (`total_asset / loan_amount`)."""
    cfg = {**IFRS9_BUSINESS_CONFIG, **(config or {})}
    total_assets = (
        df[ASSET_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).clip(lower=0.0)
    ).to_numpy(dtype=float)
    ead = pd.to_numeric(df["loan_amount"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=float)

    if stress:
        total_assets = total_assets * (1.0 - cfg["stress_collateral_haircut"])

    coverage = total_assets / ead
    low_cov = cfg["collateral_low_coverage"]
    high_cov = cfg["collateral_full_coverage"]
    lgd_min = cfg["lgd_min"]
    lgd_max = cfg["lgd_max"]

    # Interpolación lineal inversa entre cobertura baja (lgd_max) y cobertura alta (lgd_min)
    slope = (lgd_max - lgd_min) / max(high_cov - low_cov, 1e-6)
    lgd = lgd_max - (coverage - low_cov) * slope
    lgd = np.clip(lgd, lgd_min, lgd_max)

    if stress:
        lgd = np.clip(lgd + cfg["stress_lgd_addon"], lgd_min, 0.90)

    return lgd


def estimate_good_loan_profit(
    df: pd.DataFrame, config: dict[str, Any] | None = None
) -> np.ndarray:
    """Estima la ganancia financiera neta acumulada de aprobar un buen pagador."""
    cfg = {**IFRS9_BUSINESS_CONFIG, **(config or {})}
    ead = pd.to_numeric(df["loan_amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    term = pd.to_numeric(df["loan_term"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=float)
    eff_years = np.minimum(term, cfg["effective_duration_cap"])
    return ead * cfg["annual_net_spread"] * eff_years * cfg["avg_balance_factor"]


def evaluate_credit_policy(
    y_true: np.ndarray,
    pd_proba: np.ndarray,
    ead: np.ndarray,
    lgd: np.ndarray,
    good_profit: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Evalúa una política de aprobación (`pd_proba < threshold` => Approved)."""
    y_true = np.asarray(y_true, dtype=int)
    pd_proba = np.asarray(pd_proba, dtype=float)
    ead = np.asarray(ead, dtype=float)
    lgd = np.asarray(lgd, dtype=float)
    good_profit = np.asarray(good_profit, dtype=float)

    approved = pd_proba < threshold
    approved_good = approved & (y_true == 0)
    approved_bad = approved & (y_true == 1)
    rejected_good = (~approved) & (y_true == 0)

    total_approved_ead = float(ead[approved].sum())
    realized_interest_income = float(good_profit[approved_good].sum())
    realized_default_loss = float((lgd[approved_bad] * ead[approved_bad]).sum())
    net_portfolio_profit = realized_interest_income - realized_default_loss

    # Pérdida Esperada IFRS 9 sobre cartera aprobada: sum(PD_i * LGD_i * EAD_i)
    expected_loss_approved = float((pd_proba[approved] * lgd[approved] * ead[approved]).sum())
    el_rate_pct = (
        float((expected_loss_approved / total_approved_ead) * 100.0)
        if total_approved_ead > 0
        else 0.0
    )

    # Pérdida total si se aprobara el 100% sin modelo (baseline)
    baseline_loss_all = float((lgd[y_true == 1] * ead[y_true == 1]).sum())
    loss_avoided_pct = (
        float(((baseline_loss_all - realized_default_loss) / baseline_loss_all) * 100.0)
        if baseline_loss_all > 0
        else 0.0
    )

    # Retorno ajustado sobre exposición aprobada (proxy RAROC operativo)
    net_margin_on_ead_pct = (
        float((net_portfolio_profit / total_approved_ead) * 100.0)
        if total_approved_ead > 0
        else 0.0
    )
    opportunity_cost = float(good_profit[rejected_good].sum())

    return {
        "threshold": round(float(threshold), 4),
        "approval_rate_pct": round(float(approved.mean() * 100.0), 2),
        "approved_count": int(approved.sum()),
        "approved_defaults": int(approved_bad.sum()),
        "approved_ead": round(total_approved_ead, 2),
        "realized_income": round(realized_interest_income, 2),
        "realized_default_loss": round(realized_default_loss, 2),
        "net_portfolio_profit": round(net_portfolio_profit, 2),
        "expected_loss_ifrs9": round(expected_loss_approved, 2),
        "el_to_ead_pct": round(el_rate_pct, 3),
        "default_loss_avoided_pct": round(loss_avoided_pct, 2),
        "net_margin_on_ead_pct": round(net_margin_on_ead_pct, 3),
        "opportunity_cost_rejected_good": round(opportunity_cost, 2),
    }


def optimize_ifrs9_threshold(
    y_true: np.ndarray,
    pd_proba: np.ndarray,
    ead: np.ndarray,
    lgd: np.ndarray,
    good_profit: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[float, pd.DataFrame]:
    """Encuentra el punto de corte tau* que maximiza la utilidad neta de cartera."""
    cfg = {**IFRS9_BUSINESS_CONFIG, **(config or {})}
    thresholds = np.linspace(
        cfg["threshold_grid_min"],
        cfg["threshold_grid_max"],
        cfg["threshold_grid_steps"],
    )
    rows = [
        evaluate_credit_policy(y_true, pd_proba, ead, lgd, good_profit, float(t))
        for t in thresholds
    ]
    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["net_portfolio_profit"].idxmax())
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df


def plot_ifrs9_threshold_curves(
    base_curve: pd.DataFrame,
    stress_curve: pd.DataFrame,
    tau_base: float,
    tau_stress: float,
    output_path: Path = FIGURES_DIR / "ifrs9_cost_threshold_optimization.png",
) -> None:
    """Grafica Utilidad Neta de Cartera y Tasa de Pérdida Esperada (EL/EAD) en Base vs Estrés."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    # Panel 1: Utilidad Neta de Cartera (en millones)
    axes[0].plot(
        base_curve["threshold"],
        base_curve["net_portfolio_profit"] / 1e6,
        color="#27ae60",
        linewidth=2.3,
        label="Escenario Base",
    )
    axes[0].plot(
        stress_curve["threshold"],
        stress_curve["net_portfolio_profit"] / 1e6,
        color="#e67e22",
        linewidth=2.1,
        linestyle="--",
        label="Escenario Estrés (-30% colateral, +10pp LGD)",
    )
    axes[0].axvline(0.50, color="#7f8c8d", linestyle=":", label="Corte estándar (0.50)")
    axes[0].axvline(tau_base, color="#27ae60", linestyle="-.", alpha=0.8, label=f"τ* Base ({tau_base:.2f})")
    axes[0].axvline(tau_stress, color="#c0392b", linestyle="-.", alpha=0.8, label=f"τ* Estrés ({tau_stress:.2f})")
    axes[0].set_title("Utilidad Neta de Cartera vs. Punto de Corte (PD)", fontweight="bold")
    axes[0].set_xlabel("Umbral de Probabilidad de Rechazo (τ)")
    axes[0].set_ylabel("Utilidad Neta (millones)")
    axes[0].grid(linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower left", fontsize=8.5)

    # Panel 2: Tasa de Pérdida Esperada IFRS 9 (EL / EAD %)
    axes[1].plot(
        base_curve["threshold"],
        base_curve["el_to_ead_pct"],
        color="#2980b9",
        linewidth=2.3,
        label="EL / EAD (%) — Base",
    )
    axes[1].plot(
        stress_curve["threshold"],
        stress_curve["el_to_ead_pct"],
        color="#c0392b",
        linewidth=2.1,
        linestyle="--",
        label="EL / EAD (%) — Estrés",
    )
    axes[1].axvline(tau_base, color="#27ae60", linestyle="-.", alpha=0.8, label=f"τ* Base ({tau_base:.2f})")
    axes[1].axvline(tau_stress, color="#c0392b", linestyle="-.", alpha=0.8, label=f"τ* Estrés ({tau_stress:.2f})")
    axes[1].set_title("Pérdida Esperada IFRS 9 sobre Exposición (EL / EAD %)", fontweight="bold")
    axes[1].set_xlabel("Umbral de Probabilidad de Rechazo (τ)")
    axes[1].set_ylabel("EL / EAD (%)")
    axes[1].grid(linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
