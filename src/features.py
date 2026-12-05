"""Transformadores personalizados (Scikit-Learn) de Ingeniería de Variables y WoE/IV.

Preserva y robustece las clases originales del proyecto:
- `RatioGenerator` (BaseEstimator, TransformerMixin)
- `TotalAssetsGenerator` (BaseEstimator, TransformerMixin)
- `WoeGenerator` (BaseEstimator, TransformerMixin) con binning por cuantiles,
  cálculo de Information Value (IV) y compatibilidad total con `sklearn.base.clone`,
  `Pipeline` y `pandas` 2.x/3.x.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer

from src.config import ASSET_COLS


class RatioGenerator(BaseEstimator, TransformerMixin):
    """Genera un ratio entre dos columnas numéricas (ej. loan_amount / income_annum)."""

    def __init__(self, cols: list[str], column_name: str = "loan_income_ratio"):
        self.cols = cols
        self.column_name = column_name

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = pd.DataFrame(X).copy()
        numerador = pd.to_numeric(X_copy[self.cols[0]], errors="coerce")
        denominador = pd.to_numeric(X_copy[self.cols[1]], errors="coerce")
        ratio = np.where(denominador == 0, np.nan, numerador / denominador)
        return pd.DataFrame({self.column_name: ratio}, index=X_copy.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([self.column_name])


class TotalAssetsGenerator(BaseEstimator, TransformerMixin):
    """Agrega múltiples columnas de patrimonio en una sola variable (`total_asset`)."""

    def __init__(self, columns: list[str], column_name: str = "total_asset"):
        self.columns = columns
        self.column_name = column_name

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = pd.DataFrame(X).copy()
        total = X_copy[self.columns].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        return pd.DataFrame({self.column_name: total}, index=X_copy.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([self.column_name])


class CreditRatiosGenerator(BaseEstimator, TransformerMixin):
    """Genera ratios financieros complementarios de riesgo crediticio (DSTI y cobertura)."""

    def __init__(self, asset_cols: list[str] | None = None):
        self.asset_cols = asset_cols

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = pd.DataFrame(X).copy()
        cols = self.asset_cols if self.asset_cols is not None else ASSET_COLS
        total_assets = X_copy[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        income = pd.to_numeric(X_copy["income_annum"], errors="coerce")
        loan_amt = pd.to_numeric(X_copy["loan_amount"], errors="coerce")
        loan_term = pd.to_numeric(X_copy["loan_term"], errors="coerce").clip(lower=1)

        out = pd.DataFrame(index=X_copy.index)
        # Cobertura colateral: monto del préstamo sobre activos totales
        out["loan_to_asset_ratio"] = loan_amt / (total_assets.clip(lower=0) + 1.0)
        # Proxy de carga financiera anual (Debt-Service-to-Income)
        out["annual_installment_to_income"] = (loan_amt / loan_term) / (income.clip(lower=1))
        # Respaldo patrimonial relativo al ingreso anual
        out["asset_to_income_ratio"] = total_assets / (income.clip(lower=1))
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(
            [
                "loan_to_asset_ratio",
                "annual_installment_to_income",
                "asset_to_income_ratio",
            ]
        )


class WoeGenerator(BaseEstimator, TransformerMixin):
    """Transformador Weight of Evidence (WoE) con filtrado opcional por Information Value (IV).

    Aprende los cortes de cuantiles (`bin_cuts_`) y tablas WoE únicamente en `fit()`
    para garantizar cero *data leakage*, y los aplica de forma segura en `transform()`.
    """

    def __init__(self, bins: int = 10, iv_threshold: float = 0.0, smoothing: float = 0.0001):
        self.bins = bins
        self.iv_threshold = iv_threshold
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y):
        X_df = pd.DataFrame(X).copy().reset_index(drop=True)
        y_series = pd.Series(y).reset_index(drop=True).astype(int)

        self.woe_tables_: dict[str, dict] = {}
        self.iv_values_: dict[str, float] = {}
        self.features_to_keep_: list[str] = []
        self.bin_cuts_: dict[str, np.ndarray] = {}
        self.input_features_: list[str] = list(X_df.columns)

        for col in X_df.columns:
            series = X_df[col]
            if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 2:
                try:
                    _, bins_edges = pd.qcut(
                        series, q=self.bins, duplicates="drop", retbins=True
                    )
                    if len(bins_edges) >= 2:
                        bins_edges = bins_edges.astype(float)
                        bins_edges[0], bins_edges[-1] = -np.inf, np.inf
                        self.bin_cuts_[col] = bins_edges
                        x_binned = pd.cut(series, bins=bins_edges)
                    else:
                        x_binned = series.astype(str)
                except ValueError:
                    x_binned = series.astype(str)
            else:
                x_binned = series.astype(str)

            df_temp = pd.DataFrame({"feature": x_binned, "target": y_series})
            stats_df = df_temp.groupby("feature", observed=True)["target"].agg(["count", "sum"])
            stats_df.columns = ["total", "bad"]
            stats_df["good"] = stats_df["total"] - stats_df["bad"]

            bad_sum = stats_df["bad"].sum()
            good_sum = stats_df["good"].sum()

            stats_df["bad_rate"] = stats_df["bad"] / (bad_sum if bad_sum > 0 else 1.0)
            stats_df["good_rate"] = stats_df["good"] / (good_sum if good_sum > 0 else 1.0)

            stats_df["woe"] = np.log(
                (stats_df["good_rate"] + self.smoothing)
                / (stats_df["bad_rate"] + self.smoothing)
            )
            iv = float(((stats_df["good_rate"] - stats_df["bad_rate"]) * stats_df["woe"]).sum())

            self.woe_tables_[col] = stats_df["woe"].to_dict()
            self.iv_values_[col] = iv

            if iv >= self.iv_threshold:
                self.features_to_keep_.append(col)

        # Salvaguarda si el umbral IV descartara todas las columnas
        if not self.features_to_keep_:
            sorted_cols = sorted(self.iv_values_, key=self.iv_values_.get, reverse=True)
            self.features_to_keep_ = sorted_cols[: max(1, min(3, len(sorted_cols)))]

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = pd.DataFrame(X).copy()
        X_transformed = pd.DataFrame(index=X_df.index)

        for col in self.features_to_keep_:
            series = X_df[col]
            if col in self.bin_cuts_:
                x_binned = pd.cut(series, bins=self.bin_cuts_[col]).astype(object)
            else:
                x_binned = series.astype(str)

            mapped = x_binned.map(self.woe_tables_[col])
            X_transformed[col] = pd.to_numeric(mapped, errors="coerce").fillna(0.0).astype(float)

        return X_transformed

    def get_iv_summary(self) -> pd.DataFrame:
        """Devuelve un DataFrame ordenado con el Information Value (IV) y poder predictivo."""
        rows = []
        for feat, iv in self.iv_values_.items():
            if iv < 0.02:
                power = "No predictivo"
            elif iv < 0.10:
                power = "Débil"
            elif iv < 0.30:
                power = "Medio"
            elif iv < 0.50:
                power = "Fuerte"
            else:
                power = "Muy fuerte / revisar"
            rows.append(
                {
                    "feature": feat,
                    "iv": round(iv, 5),
                    "predictive_power": power,
                    "kept_by_iv": feat in self.features_to_keep_,
                }
            )
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.features_to_keep_)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Selecciona un subconjunto fijo de columnas dentro de un Pipeline (ej. salida de Boruta)."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        X_df = pd.DataFrame(X)
        self.selected_columns_ = (
            [c for c in self.columns if c in X_df.columns]
            if self.columns is not None
            else list(X_df.columns)
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = pd.DataFrame(X)
        return X_df[self.selected_columns_].copy()

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_columns_)


def build_feature_engineering_transformer() -> ColumnTransformer:
    """Construye el ColumnTransformer modular que preserva y extiende la ingeniería original."""
    ct = ColumnTransformer(
        transformers=[
            (
                "ratio_deuda",
                RatioGenerator(cols=["loan_amount", "income_annum"], column_name="loan_income_ratio"),
                ["loan_amount", "income_annum"],
            ),
            (
                "assets_totales",
                TotalAssetsGenerator(columns=ASSET_COLS, column_name="total_asset"),
                ASSET_COLS,
            ),
            (
                "ratios_credito",
                CreditRatiosGenerator(asset_cols=ASSET_COLS),
                ["income_annum", "loan_amount", "loan_term", *ASSET_COLS],
            ),
            (
                "mantener",
                "passthrough",
                ["no_of_dependents", "education", "self_employed", "loan_term", "cibil_score"],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct
