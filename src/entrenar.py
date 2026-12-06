"""Pipeline principal de entrenamiento end-to-end para Loan Approval Prediction (Credit Scoring).

Flujo de trabajo:
    1. Carga y limpieza estructural del dataset crudo (data/raw/)
    2. Partición estratificada Train/Test y guardado en data/processed/
    3. Ingeniería de variables (RatioGenerator, TotalAssetsGenerator, CreditRatiosGenerator)
       + codificación Weight of Evidence (WoeGenerator) e Information Value (IV) solo en Train
    4. Selección de características con Boruta en espacio WoE (src/seleccion.py)
    5. Optimización bayesiana con Optuna (woe_bins + hiperparámetros de Logistic Regression y XGBoost)
       libre de data leakage (src/optimizar.py)
    6. Evaluación Credit Scoring (ROC-AUC, PR-AUC, Gini, KS, F1), gráficos SHAP y registro en MLflow
    7. Persistencia del pipeline completo (incluyendo WoE y Boruta selector) en models/

Uso desde la raíz del proyecto:
    python -m src.entrenar --n-trials 35
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    IFRS9_BUSINESS_CONFIG,
    MODEL_CANDIDATES,
    MODELS_DIR,
    OPTUNA_CONFIG,
    PROCESSED_TEST_FILE,
    PROCESSED_TRAIN_FILE,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SIZE,
    WOE_CONFIG,
)
from src.evaluar import (
    evaluate_credit_model,
    plot_confusion_matrix,
    plot_roc_pr_comparison,
    plot_shap_summary,
)
from src.features import WoeGenerator, build_feature_engineering_transformer
from src.negocio import (
    compute_dynamic_lgd,
    estimate_good_loan_profit,
    evaluate_credit_policy,
    optimize_ifrs9_threshold,
    plot_ifrs9_threshold_curves,
)
from src.optimizar import build_scoring_pipeline, optimize_model_optuna
from src.seleccion import run_boruta_selection
from src.utils import (
    ensure_directories,
    load_and_clean_raw_data,
    save_json,
    save_model,
    setup_logger,
)

logger = setup_logger("entrenar")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena el pipeline de Credit Scoring con WoE/IV, Boruta y Optuna."
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=OPTUNA_CONFIG["n_trials"],
        help="Número de trials de Optuna por modelo candidato.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default=OPTUNA_CONFIG["scoring_metric"],
        choices=["f1", "recall", "roc_auc", "pr_auc"],
        help="Métrica objetivo en validación cruzada con Optuna.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODEL_CANDIDATES,
        choices=["logistic_regression", "xgboost"],
        help="Modelos candidatos a optimizar y comparar.",
    )
    parser.add_argument(
        "--skip-boruta",
        action="store_true",
        help="Omite selección Boruta y usa todas las variables transformadas en WoE.",
    )
    parser.add_argument(
        "--mlflow-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", ""),
        help="URI del servidor MLflow (opcional; por defecto usa MLFLOW_TRACKING_URI).",
    )
    return parser.parse_args()


def _log_to_mlflow(mlflow_uri: str, summary: dict[str, Any], best_pipeline: Any) -> None:
    if not mlflow_uri:
        return
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        logger.warning("MLflow no está instalado; se omite el registro en %s.", mlflow_uri)
        return

    try:
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment("loan-approval-credit-scoring")
        best_model_name = summary["best_model"]
        best_info = summary["models"][best_model_name]
        m = best_info["test_metrics"]

        with mlflow.start_run(run_name=f"woe_boruta_optuna_{best_model_name}"):
            ifrs9_opt = summary.get("ifrs9_business_kpis", {}).get("optimal_threshold_base", {})
            mlflow.log_params(
                {
                    "best_model": best_model_name,
                    "optuna_metric": summary["optuna_metric"],
                    "optuna_n_trials": summary["optuna_n_trials"],
                    "use_boruta": summary["use_boruta"],
                    "n_features_selected": summary["n_features_selected"],
                    "optimal_threshold_base": ifrs9_opt.get("threshold", 0.5),
                    **best_info["best_params"],
                }
            )
            mlflow.log_metrics(
                {
                    "cv_best_score": best_info["best_cv_score"],
                    "test_accuracy": m["accuracy"],
                    "test_precision": m["precision"],
                    "test_recall": m["recall"],
                    "test_f1": m["f1_score"],
                    "test_roc_auc": m["roc_auc"],
                    "test_pr_auc": m["pr_auc"],
                    "test_gini": m["gini"],
                    "test_ks": m["ks_statistic"],
                    "ifrs9_net_portfolio_profit": ifrs9_opt.get("net_portfolio_profit", 0.0),
                    "ifrs9_el_to_ead_pct": ifrs9_opt.get("el_to_ead_pct", 0.0),
                    "ifrs9_default_loss_avoided_pct": ifrs9_opt.get("default_loss_avoided_pct", 0.0),
                }
            )
            for fig_path in FIGURES_DIR.glob("*.png"):
                mlflow.log_artifact(str(fig_path), artifact_path="figures")
            mlflow.log_artifact(str(REPORTS_DIR / "metrics_summary.json"), artifact_path="reports")
            mlflow.sklearn.log_model(best_pipeline, artifact_path="model")
        logger.info("Experimento registrado en MLflow (%s).", mlflow_uri)
    except Exception as exc:
        logger.warning("No se pudo registrar en MLflow (%s): %s", mlflow_uri, exc)


def run_training_pipeline(
    n_trials: int = OPTUNA_CONFIG["n_trials"],
    metric: str = OPTUNA_CONFIG["scoring_metric"],
    models: list[str] | None = None,
    use_boruta: bool = True,
    mlflow_uri: str = "",
) -> dict[str, Any]:
    ensure_directories()
    models = models or MODEL_CANDIDATES

    # 1. Carga y limpieza estructural
    logger.info("1/6 Cargando y limpiando dataset crudo...")
    df = load_and_clean_raw_data()
    logger.info("Dataset listo: %d filas x %d columnas (tasa Rejected=%.2f%%).",
                df.shape[0], df.shape[1], df[TARGET_COL].mean() * 100)

    # 2. Partición estratificada Train/Test
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    logger.info("2/6 Dividiendo datos en Train/Test estratificado (test_size=%.2f)...", TEST_SIZE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    train_out = X_train.copy()
    train_out[TARGET_COL] = y_train
    test_out = X_test.copy()
    test_out[TARGET_COL] = y_test
    train_out.to_csv(PROCESSED_TRAIN_FILE, index=False)
    test_out.to_csv(PROCESSED_TEST_FILE, index=False)

    # 3. Feature Engineering + WoE/IV sobre Train para análisis IV y selección Boruta
    logger.info("3/6 Ejecutando ingeniería de variables y codificación WoE/IV sobre X_train...")
    fe = build_feature_engineering_transformer()
    X_train_fe = fe.fit_transform(X_train, y_train)
    woe_ref = WoeGenerator(bins=WOE_CONFIG["bins"], iv_threshold=0.0)
    X_train_woe = woe_ref.fit_transform(X_train_fe, y_train)
    iv_df = woe_ref.get_iv_summary()
    iv_df.to_csv(REPORTS_DIR / "woe_iv_summary.csv", index=False)

    # 4. Selección de características con Boruta en espacio WoE
    if use_boruta:
        logger.info("4/6 Ejecutando selección Boruta sobre %d variables WoE...", X_train_woe.shape[1])
        selected_features, ranking_df = run_boruta_selection(
            X_train_woe, y_train, iv_df=iv_df, save_artifacts=True
        )
        logger.info(
            "Boruta finalizado -> Confirmadas: %d | Tentativas: %d | Rechazadas: %d | Seleccionadas: %d (%s)",
            int((ranking_df["decision"] == "Confirmed").sum()),
            int((ranking_df["decision"] == "Tentative").sum()),
            int((ranking_df["decision"] == "Rejected").sum()),
            len(selected_features),
            selected_features,
        )
    else:
        selected_features = list(X_train_woe.columns)
        logger.info("4/6 Boruta omitido. Usando todas las %d variables WoE.", len(selected_features))

    save_json({"selected_features": selected_features}, MODELS_DIR / "selected_features.json")

    # 5. Optimización con Optuna por modelo candidato
    logger.info(
        "5/6 Optimizando modelos con Optuna (%d trials, métrica=%s): %s",
        n_trials,
        metric,
        models,
    )
    results_by_model: dict[str, dict[str, Any]] = {}
    pipelines_by_model: dict[str, Any] = {}
    probas_by_model: dict[str, Any] = {}
    preds_by_model: dict[str, Any] = {}

    for model_name in models:
        logger.info("  -> Optimizando '%s' (incluyendo woe_bins)...", model_name)
        best_params, best_cv_score, _ = optimize_model_optuna(
            X_train=X_train,
            y_train=y_train,
            model_name=model_name,
            selected_features=selected_features,
            n_trials=n_trials,
            scoring_metric=metric,
            random_state=RANDOM_STATE,
            save_plot=True,
        )

        pipeline = build_scoring_pipeline(
            model_name=model_name,
            params=best_params,
            selected_features=selected_features,
            random_state=RANDOM_STATE,
        )
        pipeline.fit(X_train, y_train)

        test_metrics, y_pred, y_proba = evaluate_credit_model(pipeline, X_test, y_test)
        results_by_model[model_name] = {
            "best_cv_score": best_cv_score,
            "best_params": best_params,
            "test_metrics": test_metrics,
        }
        pipelines_by_model[model_name] = pipeline
        probas_by_model[model_name] = y_proba
        preds_by_model[model_name] = y_pred

        logger.info(
            "     [%s] CV %s=%.4f | Test F1=%.4f | Recall=%.4f | Precision=%.4f | ROC-AUC=%.4f | Gini=%.4f | KS=%.4f",
            model_name,
            metric,
            best_cv_score,
            test_metrics["f1_score"],
            test_metrics["recall"],
            test_metrics["precision"],
            test_metrics["roc_auc"],
            test_metrics["gini"],
            test_metrics["ks_statistic"],
        )

    # 6. Selección del modelo ganador (mejor F1 en test)
    best_model_name = max(
        results_by_model.keys(),
        key=lambda m: (
            results_by_model[m]["test_metrics"]["f1_score"],
            results_by_model[m]["test_metrics"]["roc_auc"],
        ),
    )
    best_pipeline = pipelines_by_model[best_model_name]

    logger.info(
        "6/7 Modelo ganador: '%s' (F1=%.4f, ROC-AUC=%.4f, Gini=%.4f, KS=%.4f)",
        best_model_name,
        results_by_model[best_model_name]["test_metrics"]["f1_score"],
        results_by_model[best_model_name]["test_metrics"]["roc_auc"],
        results_by_model[best_model_name]["test_metrics"]["gini"],
        results_by_model[best_model_name]["test_metrics"]["ks_statistic"],
    )

    # 7. Motor económico IFRS 9 (EL = PD * LGD * EAD) + Stress Test en OOF (sin data leakage)
    logger.info("7/7 Optimizando punto de corte IFRS 9 (Escenario Base y Escenario Estrés)...")
    skf_oof = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_pipe = build_scoring_pipeline(
        model_name=best_model_name,
        params=results_by_model[best_model_name]["best_params"],
        selected_features=selected_features,
        random_state=RANDOM_STATE,
    )
    oof_pd = cross_val_predict(
        oof_pipe, X_train, y_train, cv=skf_oof, method="predict_proba", n_jobs=-1
    )[:, 1]

    ead_tr = X_train["loan_amount"].to_numpy(dtype=float)
    lgd_tr_base = compute_dynamic_lgd(X_train, stress=False)
    lgd_tr_stress = compute_dynamic_lgd(X_train, stress=True)
    profit_tr = estimate_good_loan_profit(X_train)

    tau_base, _ = optimize_ifrs9_threshold(
        y_train.to_numpy(), oof_pd, ead_tr, lgd_tr_base, profit_tr
    )
    tau_stress, _ = optimize_ifrs9_threshold(
        y_train.to_numpy(), oof_pd, ead_tr, lgd_tr_stress, profit_tr
    )

    ead_te = X_test["loan_amount"].to_numpy(dtype=float)
    lgd_te_base = compute_dynamic_lgd(X_test, stress=False)
    lgd_te_stress = compute_dynamic_lgd(X_test, stress=True)
    profit_te = estimate_good_loan_profit(X_test)
    best_test_pd = probas_by_model[best_model_name]

    _, base_curve_te = optimize_ifrs9_threshold(
        y_test.to_numpy(), best_test_pd, ead_te, lgd_te_base, profit_te
    )
    _, stress_curve_te = optimize_ifrs9_threshold(
        y_test.to_numpy(), best_test_pd, ead_te, lgd_te_stress, profit_te
    )
    plot_ifrs9_threshold_curves(base_curve_te, stress_curve_te, tau_base, tau_stress)

    policy_all = evaluate_credit_policy(
        y_test.to_numpy(), best_test_pd, ead_te, lgd_te_base, profit_te, threshold=1.01
    )
    policy_default = evaluate_credit_policy(
        y_test.to_numpy(), best_test_pd, ead_te, lgd_te_base, profit_te, threshold=0.50
    )
    policy_base_opt = evaluate_credit_policy(
        y_test.to_numpy(), best_test_pd, ead_te, lgd_te_base, profit_te, threshold=tau_base
    )
    policy_stress_opt = evaluate_credit_policy(
        y_test.to_numpy(), best_test_pd, ead_te, lgd_te_stress, profit_te, threshold=tau_stress
    )

    profit_gain_vs_050 = round(
        policy_base_opt["net_portfolio_profit"] - policy_default["net_portfolio_profit"], 2
    )
    profit_gain_vs_050_pct = (
        round((profit_gain_vs_050 / abs(policy_default["net_portfolio_profit"])) * 100.0, 2)
        if policy_default["net_portfolio_profit"] != 0
        else 0.0
    )

    logger.info(
        "     [IFRS 9 Base] τ=0.50 -> Utilidad=%.2fM | EL/EAD=%.2f%% | Pérdida Evitada=%.1f%%",
        policy_default["net_portfolio_profit"] / 1e6,
        policy_default["el_to_ead_pct"],
        policy_default["default_loss_avoided_pct"],
    )
    logger.info(
        "     [IFRS 9 Base] τ*=%.2f -> Utilidad=%.2fM (%+.2f%%) | EL/EAD=%.2f%% | Pérdida Evitada=%.1f%% | Aprobación=%.1f%%",
        tau_base,
        policy_base_opt["net_portfolio_profit"] / 1e6,
        profit_gain_vs_050_pct,
        policy_base_opt["el_to_ead_pct"],
        policy_base_opt["default_loss_avoided_pct"],
        policy_base_opt["approval_rate_pct"],
    )
    logger.info(
        "     [IFRS 9 Estrés] τ*_stress=%.2f -> Utilidad=%.2fM | EL/EAD=%.2f%% | Pérdida Evitada=%.1f%%",
        tau_stress,
        policy_stress_opt["net_portfolio_profit"] / 1e6,
        policy_stress_opt["el_to_ead_pct"],
        policy_stress_opt["default_loss_avoided_pct"],
    )

    ifrs9_kpis = {
        "assumptions": IFRS9_BUSINESS_CONFIG,
        "optimal_threshold_base_oof": round(tau_base, 4),
        "optimal_threshold_stress_oof": round(tau_stress, 4),
        "approve_all_baseline": policy_all,
        "default_threshold_050": policy_default,
        "optimal_threshold_base": policy_base_opt,
        "optimal_threshold_stress": policy_stress_opt,
        "profit_gain_vs_050": profit_gain_vs_050,
        "profit_gain_vs_050_pct": profit_gain_vs_050_pct,
    }
    save_json(
        {
            "optimal_threshold_base": round(tau_base, 4),
            "optimal_threshold_stress": round(tau_stress, 4),
            "assumptions": IFRS9_BUSINESS_CONFIG,
            "test_kpis_base": policy_base_opt,
            "test_kpis_stress": policy_stress_opt,
        },
        MODELS_DIR / "decision_policy.json",
    )

    save_model(best_pipeline, MODELS_DIR / "best_credit_pipeline.joblib")
    plot_confusion_matrix(y_test, preds_by_model[best_model_name], best_model_name)
    plot_roc_pr_comparison(y_test, probas_by_model)
    plot_shap_summary(best_pipeline, X_train, X_test, best_model_name)

    summary = {
        "best_model": best_model_name,
        "optuna_metric": metric,
        "optuna_n_trials": n_trials,
        "use_boruta": use_boruta,
        "n_features_total": int(X_train_woe.shape[1]),
        "n_features_selected": len(selected_features),
        "selected_features": selected_features,
        "ifrs9_business_kpis": ifrs9_kpis,
        "models": results_by_model,
    }
    save_json(summary, REPORTS_DIR / "metrics_summary.json")
    _log_to_mlflow(mlflow_uri=mlflow_uri, summary=summary, best_pipeline=best_pipeline)
    logger.info("Pipeline completado exitosamente. Artefactos guardados en %s y %s.", MODELS_DIR, FIGURES_DIR)
    return summary


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        n_trials=args.n_trials,
        metric=args.metric,
        models=args.models,
        use_boruta=not args.skip_boruta,
        mlflow_uri=args.mlflow_uri,
    )
