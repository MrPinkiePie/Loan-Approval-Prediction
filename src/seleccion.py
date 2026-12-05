"""Selección de características con Boruta sobre espacio WoE + visualización de IV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier

from src.config import BORUTA_CONFIG, FIGURES_DIR, REPORTS_DIR


def run_boruta_selection(
    X_train_woe: pd.DataFrame,
    y_train: pd.Series,
    iv_df: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    save_artifacts: bool = True,
) -> tuple[list[str], pd.DataFrame]:
    """Ejecuta BorutaPy sobre las variables transformadas en WoE (solo en entrenamiento).

    Parameters
    ----------
    X_train_woe : pd.DataFrame
        Matriz de entrenamiento ya transformada a WoE (cero fuga de datos).
    y_train : pd.Series
        Variable objetivo binaria (0=Approved, 1=Rejected).
    iv_df : pd.DataFrame, optional
        Tabla de Information Value (IV) para enriquecer el reporte comparativo.
    config : dict, optional
        Parámetros de Boruta.
    save_artifacts : bool, default=True
        Si es True, guarda CSV y gráfico en `reports/`.

    Returns
    -------
    selected_features : list[str]
        Variables confirmadas (y opcionalmente tentativas) por Boruta.
    ranking_df : pd.DataFrame
        Tabla combinada con ranking Boruta, importancia RF e IV.
    """
    cfg = {**BORUTA_CONFIG, **(config or {})}

    rf = RandomForestClassifier(
        n_jobs=-1,
        class_weight="balanced",
        max_depth=cfg["rf_max_depth"],
        random_state=cfg["random_state"],
    )

    boruta = BorutaPy(
        estimator=rf,
        n_estimators=cfg["n_estimators"],
        max_iter=cfg["max_iter"],
        alpha=cfg["alpha"],
        perc=cfg["perc"],
        random_state=cfg["random_state"],
        verbose=0,
    )
    boruta.fit(X_train_woe.to_numpy(), y_train.to_numpy())

    rf_ref = RandomForestClassifier(
        n_estimators=300,
        n_jobs=-1,
        class_weight="balanced",
        max_depth=cfg["rf_max_depth"],
        random_state=cfg["random_state"],
    )
    rf_ref.fit(X_train_woe, y_train)

    decisions = [
        "Confirmed" if c else ("Tentative" if t else "Rejected")
        for c, t in zip(boruta.support_, boruta.support_weak_)
    ]

    ranking_df = pd.DataFrame(
        {
            "feature": X_train_woe.columns,
            "decision": decisions,
            "boruta_rank": boruta.ranking_,
            "rf_importance": rf_ref.feature_importances_,
        }
    )

    if iv_df is not None and not iv_df.empty:
        ranking_df = ranking_df.merge(iv_df[["feature", "iv", "predictive_power"]], on="feature", how="left")

    ranking_df = ranking_df.sort_values(
        by=["boruta_rank", "rf_importance"], ascending=[True, False]
    ).reset_index(drop=True)

    if cfg.get("include_tentative", True):
        mask = ranking_df["decision"].isin(["Confirmed", "Tentative"])
    else:
        mask = ranking_df["decision"] == "Confirmed"

    selected_features = ranking_df.loc[mask, "feature"].tolist()
    if not selected_features:
        selected_features = ranking_df.head(4)["feature"].tolist()

    if save_artifacts:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        ranking_df.to_csv(REPORTS_DIR / "boruta_ranking.csv", index=False)
        _plot_boruta_and_iv(ranking_df, FIGURES_DIR / "boruta_iv_selection.png")

    return selected_features, ranking_df


def _plot_boruta_and_iv(ranking_df: pd.DataFrame, output_path: Path) -> None:
    """Genera un panel comparativo de selección Boruta (RF importance) e Information Value (IV)."""
    palette = {"Confirmed": "#2ecc71", "Tentative": "#f39c12", "Rejected": "#e74c3c"}
    plot_df = ranking_df.sort_values("rf_importance", ascending=True)
    colors = [palette[d] for d in plot_df["decision"]]

    has_iv = "iv" in plot_df.columns
    ncols = 2 if has_iv else 1
    fig, axes = plt.subplots(1, ncols, figsize=(13 if has_iv else 8, max(4.5, len(plot_df) * 0.48)))
    if not has_iv:
        axes = [axes]

    axes[0].barh(plot_df["feature"], plot_df["rf_importance"], color=colors, edgecolor="#2c3e50")
    axes[0].set_title("Selección Boruta (Importancia RF)", fontweight="bold")
    axes[0].set_xlabel("Importancia media (Gini)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in palette.items()]
    axes[0].legend(handles=handles, title="Decisión Boruta", loc="lower right")

    if has_iv:
        iv_df = ranking_df.sort_values("iv", ascending=True)
        iv_colors = [palette[d] for d in iv_df["decision"]]
        axes[1].barh(iv_df["feature"], iv_df["iv"], color=iv_colors, edgecolor="#2c3e50")
        axes[1].axvline(0.02, color="#7f8c8d", linestyle="--", label="IV = 0.02 (Débil)")
        axes[1].axvline(0.10, color="#2980b9", linestyle="--", label="IV = 0.10 (Medio)")
        axes[1].set_title("Information Value (IV) en Espacio WoE", fontweight="bold")
        axes[1].set_xlabel("Information Value (IV)")
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)
        axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
