"""Evaluación de Credit Scoring (ROC-AUC, PR-AUC, Gini, KS, F1) e interpretabilidad SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR


def compute_ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Calcula el estadístico Kolmogorov-Smirnov (KS) estándar en riesgo crediticio."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    ks_stat, _ = ks_2samp(y_proba[y_true == 1], y_proba[y_true == 0])
    return float(ks_stat)


def evaluate_credit_model(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evalúa un pipeline de Credit Scoring sobre el conjunto de prueba."""
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_proba))
    gini = 2.0 * roc_auc - 1.0
    ks = compute_ks_statistic(y_test.to_numpy(), y_proba)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "gini": gini,
        "ks_statistic": ks,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
    }
    return metrics, y_pred, y_proba


def plot_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path = FIGURES_DIR / "confusion_matrix.png",
) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Approved (0)", "Rejected (1)"],
        yticklabels=["Approved (0)", "Rejected (1)"],
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusión — Modelo Ganador ({model_name})", fontweight="bold")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor Real")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_comparison(
    y_test: pd.Series,
    probas_by_model: dict[str, np.ndarray],
    output_path: Path = FIGURES_DIR / "roc_pr_curves.png",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, y_proba in probas_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        gini_val = 2 * auc_val - 1
        axes[0].plot(
            fpr, tpr, linewidth=2, label=f"{name} (AUC={auc_val:.3f}, Gini={gini_val:.3f})"
        )
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Curva ROC por Modelo (WoE + Boruta + Optuna)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(linestyle="--", alpha=0.4)

    baseline = float(np.mean(y_test))
    for name, y_proba in probas_by_model.items():
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ap_val = average_precision_score(y_test, y_proba)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (AP={ap_val:.3f})")
    axes[1].axhline(baseline, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline:.2f})")
    axes[1].set_title("Curva Precision-Recall por Modelo", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_summary(
    pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str,
    output_path: Path = FIGURES_DIR / "shap_summary.png",
) -> None:
    """Genera gráfico SHAP sobre las variables WoE seleccionadas por Boruta."""
    # Transformar con las etapas previas al clasificador
    preproc = pipeline[:-1]
    X_tr_trans = preproc.transform(X_train)
    X_te_trans = preproc.transform(X_test)
    clf = pipeline.named_steps["modelo"]

    if model_name == "xgboost":
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_te_trans)
    else:
        explainer = shap.LinearExplainer(clf, X_tr_trans)
        shap_values = explainer.shap_values(X_te_trans)

    plt.figure(figsize=(10, 5.5))
    shap.summary_plot(shap_values, X_te_trans, show=False)
    plt.title(f"Interpretabilidad SHAP (Espacio WoE) — {model_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
