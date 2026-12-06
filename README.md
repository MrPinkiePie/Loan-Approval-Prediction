# 🏦 End-to-End Credit Scoring & MLOps Pipeline (Loan Approval Prediction)

Sistema modular de **Credit Scoring** bajo arquitectura **Cookiecutter Data Science** y **MLOps** para predicción de aprobación/rechazo de créditos. Preserva y robustece los transformadores personalizados de Scikit-Learn (**`RatioGenerator`**, **`TotalAssetsGenerator`**, **`WoeGenerator`** con *Weight of Evidence / Information Value*) e integra un **EDA estadístico robusto**, **selección de características con Boruta**, **optimización bayesiana con Optuna** (incluyendo `woe_bins` dentro de CV sin *data leakage*), **SHAP**, **MLflow**, **FastAPI**, **Docker / Docker Compose** y **GitHub Actions CI**.

---

## 📁 Estructura del Proyecto (Cookiecutter Data Science)

```text
Loan-Approval-Prediction/
├── .github/workflows/
│   └── mlops-ci.yml                  # CI/CD: pytest + validación de build Docker
├── data/
│   ├── raw/                          # Dataset crudo (loan_approval_dataset.csv)
│   ├── interim/                      # Datos intermedios
│   └── processed/                    # Splits estratificados train/test limpios
├── notebooks/
│   └── 01_eda_robusto.ipynb          # EDA estadístico, outliers, WoE/IV e interacciones
├── src/
│   ├── __init__.py
│   ├── config.py                     # Rutas, semillas, parámetros WoE, Boruta y Optuna
│   ├── utils.py                      # Limpieza estructural, logging y persistencia
│   ├── features.py                   # RatioGenerator, TotalAssetsGenerator, CreditRatiosGenerator, WoeGenerator, ColumnSelector
│   ├── seleccion.py                  # Selección formal con Boruta en espacio WoE + gráfico IV
│   ├── optimizar.py                  # Optuna (TPE) optimizando woe_bins + Logistic Regression / XGBoost
│   ├── evaluar.py                    # Métricas Credit Scoring (ROC-AUC, PR-AUC, Gini, KS, F1) + SHAP
│   ├── negocio.py                    # Motor IFRS 9 (EL = PD×LGD×EAD), matriz de costos y stress test
│   ├── entrenar.py                   # CLI end-to-end de entrenamiento + registro en MLflow
│   └── api.py                        # API REST de Credit Scoring con umbral óptimo y EL IFRS 9 (FastAPI)
├── tests/
│   └── test_pipeline.py              # Pruebas unitarias (WoE, motor IFRS 9 y API FastAPI)
├── models/
│   ├── best_credit_pipeline.joblib   # Pipeline completo serializado (FE -> WoE -> Boruta -> Modelo)
│   ├── decision_policy.json          # Punto de corte óptimo IFRS 9 (base y estrés) y KPIs
│   └── selected_features.json        # Variables confirmadas por Boruta
├── reports/
│   ├── woe_iv_summary.csv            # Information Value (IV) y poder predictivo por variable
│   ├── boruta_ranking.csv            # Ranking combinado Boruta + RF Importance + IV
│   ├── metrics_summary.json          # Métricas completas e hiperparámetros óptimos
│   └── figures/                      # Gráficos del EDA, Boruta/IV, Optuna, ROC/PR y SHAP
├── Dockerfile                        # Imagen reproducible (entrenamiento e inferencia)
├── docker-compose.yml                # Orquestación MLOps: MLflow + Trainer + FastAPI
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🔬 Metodología y Mejoras Técnicas

1. **EDA Estadístico Robusto (`notebooks/01_eda_robusto.ipynb`):**
   - Auditoría de calidad (4,269 solicitudes, 0 nulos, 0 duplicados, detección de valores negativos en `residential_assets_value` y naturaleza sintética uniforme de ingresos).
   - Pruebas **Mann-Whitney U** (numéricas) y **Chi-cuadrado + V de Cramér** (categóricas), mapas de calor (`cibil_score × loan_term`) y diagnóstico de **WoE / IV**.
2. **Transformadores Personalizados Scikit-Learn (`src/features.py`):**
   - Se preservan y endurecen **`RatioGenerator`**, **`TotalAssetsGenerator`** y **`WoeGenerator`** (`BaseEstimator`, `TransformerMixin`) con compatibilidad completa con `sklearn.base.clone()`, `ColumnTransformer(..., verbose_feature_names_out=False)` y `Pipeline`.
   - Se añade **`CreditRatiosGenerator`** con ratios financieros clave de riesgo: `annual_installment_to_income` (proxy DSTI, **2.º mayor IV = 0.176**), `loan_to_asset_ratio` y `asset_to_income_ratio`.
3. **Selección de Características con Boruta + IV (`src/seleccion.py`):**
   - De **10** variables en espacio WoE, Boruta seleccionó **7** (`cibil_score`, `loan_term`, `loan_income_ratio`, `annual_installment_to_income`, `loan_to_asset_ratio`, `total_asset`, `asset_to_income_ratio`) y descartó las 3 variables de ruido (`no_of_dependents`, `self_employed`, `education`, todas con IV < 0.001).
4. **Optimización Bayesiana con Optuna (`src/optimizar.py`):**
   - Optimiza simultáneamente `woe_bins` (dentro de cada fold de `StratifiedKFold`, **cero *data leakage***) y los hiperparámetros de **Regresión Logística** (estándar regulatorio Basilea / IFRS 9) y **XGBoost**.

---

## 📊 Resultados de Credit Scoring (Test Set Estratificado, n = 854)

| Modelo (WoE + Boruta + Optuna) | Accuracy | F1 (Rejected) | Recall | Precision | ROC-AUC | Gini | KS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Ganador F1 & KS)* | **98.7%** | **98.3%** | 97.8% | **98.8%** | 0.9943 | 0.9886 | **0.9764** |
| **XGBoost** | 98.5% | 98.0% | **98.8%** | 97.3% | **0.9968** | **0.9937** | 0.9738 |
| *Versión original (LogReg + WoE manual)* | *96.0%* | *95.0%* | *96.0%* | *94.0%* | *—* | *—* | *—* |

> **Conclusión de Negocio:** La **Regresión Logística** sobre espacio **WoE** optimizado con **Boruta + Optuna** (`woe_bins=12`) alcanza **98.7% de Accuracy**, **98.3% de F1-Score** y **KS = 0.9764**, superando a XGBoost en F1/KS y manteniendo interpretabilidad total exigida por regulación financiera (Basilea / IFRS 9).

---

## 💰 KPIs Económicos IFRS 9 (`EL = PD × LGD × EAD`), Matriz de Costos y Stress Test

Dado que el dataset es sintético y presenta alta separabilidad estadística, se implementó un **motor de decisión financiera** (`src/negocio.py`) que traduce las probabilidades de incumplimiento (`PD`) a rentabilidad neta de cartera:
- **EAD:** `loan_amount` real de cada solicitud.
- **LGD dinámica:** función de la cobertura colateral (`total_asset / loan_amount`), acotada entre **25% y 75%**.
- **Optimización sin *data leakage*:** el punto de corte óptimo ($\tau^* = 0.43$) se calibra sobre probabilidades *out-of-fold* en entrenamiento maximizando la utilidad neta esperada, y se evalúa en Test tanto en **Escenario Base** como en **Escenario de Estrés Macroeconómico** (-30% en valor de garantías y +10 pp de severidad LGD).

| Política de Decisión (Test Set, n = 854) | Umbral ($\tau$) | Tasa de Aprobación | EL / EAD (%) | Pérdida por Default Evitada | Margen Neto / EAD | Utilidad Neta de Cartera |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corte Estándar (Base)** | 0.50 | 62.6% | 0.69% | 98.47% | 7.67% | 625.34 M |
| **Corte Económico Óptimo (Base)** | **0.43** | **62.4%** | **0.67%** | **98.47%** | **7.70%** | **624.75 M** |
| **Corte Económico en Estrés** *(-30% garantías, +10pp LGD)* | **0.43** | **62.4%** | **1.12%** | **98.49%** | **7.54%** | **612.19 M** |

![Optimización Económica IFRS 9 Base y Estrés](reports/figures/ifrs9_cost_threshold_optimization.png)

---

## 📈 Visualizaciones Destacadas

### Selección Boruta e Information Value (IV)
![Selección Boruta e Information Value](reports/figures/boruta_iv_selection.png)

### Curvas ROC y Precision-Recall
![Curvas ROC y Precision-Recall](reports/figures/roc_pr_curves.png)

### Interpretabilidad SHAP (Espacio WoE)
![SHAP Summary Plot](reports/figures/shap_summary.png)

---

## ⚙️ Arquitectura MLOps (Docker + MLflow + FastAPI + GitHub Actions)

```mermaid
flowchart LR
    A["Dataset Crudo (data/raw)"] --> B["Trainer Container (src/entrenar.py)"]
    B -->|"FE + WoE/IV + Boruta + Optuna + SHAP"| C["MLflow Server (:5000)"]
    B -->|"best_credit_pipeline.joblib"| D["Volumen Compartido (models/)"]
    D --> E["FastAPI Credit Scoring (:8000)"]
    E -->|"GET /health, POST /predict, /predict/batch"| F["Sistema de Originación"]
    G["GitHub Actions (mlops-ci.yml)"] -->|"pytest + docker build"| E
```

### Levantar el entorno MLOps con Docker Compose

```bash
# 1. Levantar MLflow UI (http://localhost:5000) y la API FastAPI (http://localhost:8000/docs)
docker compose up --build -d

# 2. (Opcional) Re-entrenar el pipeline en contenedor registrando experimento y artefactos en MLflow
docker compose --profile train run --rm trainer

# 3. Evaluar una solicitud de crédito vía REST
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000
  }'
```

---

## 🚀 Ejecución Local (sin Docker)

```bash
# 1. Clonar e instalar dependencias
git clone https://github.com/MrPinkiePie/Loan-Approval-Prediction.git
cd Loan-Approval-Prediction
pip install -r requirements.txt

# 2. Entrenar pipeline completo (WoE/IV + Boruta + Optuna + SHAP)
python -m src.entrenar --n-trials 30

# 3. Ejecutar pruebas automatizadas
pytest -v tests/

# 4. Levantar la API localmente
uvicorn src.api:app --reload --port 8000
```

Para revisar el EDA completo, abre [notebooks/01_eda_robusto.ipynb](notebooks/01_eda_robusto.ipynb).

---

*Autor: Luis Mauricio Aguirre Stornaiuolo — [LinkedIn](https://www.linkedin.com/in/mauriciostornaiuolope)*
