"""Optimización bayesiana con Optuna para Credit Scoring (WoE + Logistic Regression / XGBoost)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import FIGURES_DIR, OPTUNA_CONFIG, RANDOM_STATE
from src.features import ColumnSelector, WoeGenerator, build_feature_engineering_transformer

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_scoring_pipeline(
    model_name: str,
    params: dict[str, Any],
    selected_features: list[str] | None = None,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Construye un Pipeline end-to-end libre de fuga de datos:
    `ColumnTransformer (ratios + total_asset)` -> `WoeGenerator` -> `ColumnSelector (Boruta)` -> `Classifier`.
    """
    params = dict(params)
    woe_bins = int(params.pop("woe_bins", 10))

    if model_name == "logistic_regression":
        clf = LogisticRegression(
            C=params.get("C", 1.0),
            solver=params.get("solver", "lbfgs"),
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
    elif model_name == "xgboost":
        clf = XGBClassifier(
            **params,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Modelo no soportado: {model_name}")

    pipe = Pipeline(
        steps=[
            ("ingenieria", build_feature_engineering_transformer()),
            ("woe", WoeGenerator(bins=woe_bins, iv_threshold=0.0)),
            ("selector", ColumnSelector(columns=selected_features)),
            ("modelo", clf),
        ]
    )
    return pipe


def _score_fold(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, metric: str) -> float:
    if metric == "f1":
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric == "recall":
        return float(recall_score(y_true, y_pred, zero_division=0))
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, y_proba))
    if metric == "pr_auc":
        return float(average_precision_score(y_true, y_proba))
    raise ValueError(f"Métrica no soportada: {metric}")


def optimize_model_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    selected_features: list[str] | None = None,
    n_trials: int | None = None,
    scoring_metric: str | None = None,
    cv_folds: int | None = None,
    random_state: int = RANDOM_STATE,
    save_plot: bool = True,
) -> tuple[dict[str, Any], float, optuna.Study]:
    """Optimiza hiperparámetros de WoE (`woe_bins`) y del clasificador usando Optuna y StratifiedKFold.

    Al ajustar `WoeGenerator` dentro de cada fold de CV, los cortes de cuantiles y pesos WoE
    se aprenden estrictamente en el fold de entrenamiento (cero *data leakage*).
    """
    n_trials = n_trials or OPTUNA_CONFIG["n_trials"]
    scoring_metric = scoring_metric or OPTUNA_CONFIG["scoring_metric"]
    cv_folds = cv_folds or OPTUNA_CONFIG["cv_folds"]

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    y_np = y_train.to_numpy()

    def objective(trial: optuna.Trial) -> float:
        if model_name == "logistic_regression":
            params = {
                "woe_bins": trial.suggest_int("woe_bins", 5, 15),
                "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
                "solver": trial.suggest_categorical("solver", ["lbfgs", "liblinear"]),
            }
        elif model_name == "xgboost":
            params = {
                "woe_bins": trial.suggest_int("woe_bins", 5, 15),
                "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 2.5),
            }
        else:
            raise ValueError(f"Modelo no soportado: {model_name}")

        fold_scores = []
        for tr_idx, val_idx in skf.split(X_train, y_np):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            pipe = build_scoring_pipeline(
                model_name=model_name,
                params=params,
                selected_features=selected_features,
                random_state=random_state,
            )
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_val)
            y_proba = pipe.predict_proba(X_val)[:, 1]
            fold_scores.append(_score_fold(y_val.to_numpy(), y_pred, y_proba, scoring_metric))

        return float(np.mean(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=f"credit_scoring_{model_name}_{scoring_metric}",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    if save_plot:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _plot_optuna_history(
            study=study,
            model_name=model_name,
            metric=scoring_metric,
            output_path=FIGURES_DIR / f"optuna_history_{model_name}.png",
        )

    return study.best_params, float(study.best_value), study


def _plot_optuna_history(
    study: optuna.Study, model_name: str, metric: str, output_path: Path
) -> None:
    trials = [t for t in study.trials if t.value is not None]
    nums = [t.number for t in trials]
    vals = [t.value for t in trials]
    best_acc = np.maximum.accumulate(vals)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(nums, vals, alpha=0.65, color="#3498db", label="Valor del trial")
    ax.plot(nums, best_acc, color="#e74c3c", linewidth=2.2, label="Mejor valor acumulado")
    ax.set_title(
        f"Historial Optuna — {model_name} ({metric.upper()})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Trial")
    ax.set_ylabel(f"CV {metric.upper()}")
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
