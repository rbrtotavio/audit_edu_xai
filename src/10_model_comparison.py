"""
Comparação de algoritmos (justificativa da escolha do XGBoost) — análise complementar.

Para cada edição (2019–2021), no MESMO split treino/teste de 03_trainer.py / 04_audit_engine.py
(sampled_{ano}.parquet; 80/20, stratify=y, random_state=42), treina dois modelos de referência
com o MESMO pré-processamento (ColumnTransformer + OneHotEncoder(handle_unknown="ignore")) e o
MESMO protocolo de seleção (GridSearchCV(cv=5, scoring="roc_auc")), em grades compactas de
tamanho comparável à do XGBoost:
  - Regressão Logística: solver "lbfgs" (determinístico), max_iter=2000, C ∈ {0,1; 1; 10};
  - Random Forest: random_state=42, n_jobs=-1 (o resultado do RF não depende de n_jobs com a
    semente fixa), n_estimators ∈ {50, 100}, max_depth ∈ {5, 10}.
O XGBoost NÃO é retreinado: a linha dele é lida de model_metrics_{ano}.parquet e fairness_metrics_{ano}.parquet.

Métricas no TESTE: accuracy, precision, recall, f1, roc_auc; melhores hiperparâmetros (texto
JSON); best_cv_roc_auc (média nas 5 dobras do treino); fit_seconds = wall-clock do fit do
GridSearch (DEPENDENTE DA MÁQUINA; não comparável entre ambientes, e nulo para o XGBoost).
Equidade (sem bootstrap): para cada atributo protegido, o menor DI, o subgrupo correspondente,
o grupo de referência e o nº de subgrupos em alerta (DI < 0,8), via calculate_fairness_metrics.

Saída: data/outputs/model_comparison.parquet — formato LARGO, uma linha por (year, model).
"""
import json
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUTS_DIR = BASE_DIR / "data" / "outputs"

_spec = spec_from_file_location("audit_engine", Path(__file__).resolve().parent / "04_audit_engine.py")
audit_engine = module_from_spec(_spec)
_spec.loader.exec_module(audit_engine)

YEARS = [2019, 2020, 2021]
FEATURE_COLS = audit_engine.FEATURE_COLS
TARGET_COL = audit_engine.TARGET_COL
TEST_SIZE = audit_engine.TEST_SIZE
RANDOM_STATE = audit_engine.RANDOM_STATE
DI_THRESHOLD = audit_engine.DI_THRESHOLD

MODELS = {
    "logistic_regression": (
        LogisticRegression(solver="lbfgs", max_iter=2000),
        {"classifier__C": [0.1, 1.0, 10.0]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {"classifier__n_estimators": [50, 100], "classifier__max_depth": [5, 10]},
    ),
}


def make_pipeline(estimator) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURE_COLS)],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])


def fairness_summary(fair: pd.DataFrame) -> dict:
    out = {}
    for attr in audit_engine.PROTECTED_ATTRIBUTES:
        f = fair[fair["protected_attribute"] == attr]
        worst = f.loc[f["disparate_impact"].idxmin()]
        key = attr.lower()
        out[f"min_di_{key}"] = float(worst["disparate_impact"])
        out[f"min_di_group_{key}"] = str(worst["group"])
        out[f"reference_group_{key}"] = str(worst["reference_group"])
        out[f"n_groups_alert_{key}"] = int(f["alert_di_low"].sum())
        out[f"n_groups_{key}"] = int(len(f))
    return out


def run_year(year: int) -> list:
    df = pd.read_parquet(PROCESSED_DATA_DIR / f"sampled_{year}.parquet")
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    X_test_ref, _ = audit_engine.reproduce_test_split(df)
    if not X_test_ref.index.equals(X_test.index):
        raise AssertionError("Split diferente do de 04_audit_engine.py.")

    rows = []
    for name, (estimator, grid) in MODELS.items():
        gs = GridSearchCV(make_pipeline(estimator), grid, cv=5, scoring="roc_auc", n_jobs=-1)
        t0 = time.perf_counter()
        gs.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        best = gs.best_estimator_
        y_pred = best.predict(X_test)
        y_proba = best.predict_proba(X_test)[:, 1]
        df_eval = X_test.copy()
        df_eval["y_true"] = y_test.to_numpy()
        df_eval["y_pred"] = y_pred
        fair = audit_engine.calculate_fairness_metrics(df_eval, year)
        params = {k.replace("classifier__", ""): v for k, v in gs.best_params_.items()}
        rows.append({
            "year": year, "eval_split": "test", "model": name, "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
            "best_cv_roc_auc": float(gs.best_score_),
            "best_params": json.dumps(params, sort_keys=True),
            "grid_size": int(len(gs.cv_results_["params"])),
            "fit_seconds": float(fit_s),
            "retrained_here": True,
            **fairness_summary(fair),
        })
        print(f"  {year} {name:20s} auc={rows[-1]['roc_auc']:.4f} f1={rows[-1]['f1']:.4f} "
              f"params={params} ({fit_s:.1f} s)")

    mm = pd.read_parquet(OUTPUTS_DIR / f"model_metrics_{year}.parquet").iloc[0]
    fx = pd.read_parquet(OUTPUTS_DIR / f"fairness_metrics_{year}.parquet")
    rows.append({
        "year": year, "eval_split": "test", "model": "xgboost", "n_train": int(len(X_train)),
        "n_test": int(mm["n_test"]),
        **{m: float(mm[m]) for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
        "best_cv_roc_auc": np.nan,
        "best_params": json.dumps({"learning_rate": float(mm["learning_rate"]),
                                   "max_depth": int(mm["max_depth"]),
                                   "n_estimators": int(mm["n_estimators"])}, sort_keys=True),
        "grid_size": 8,
        "fit_seconds": np.nan,
        "retrained_here": False,
        **fairness_summary(fx),
    })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    rows = []
    for yr in YEARS:
        rows += run_year(yr)
    out = pd.DataFrame(rows)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTPUTS_DIR / "model_comparison.parquet", engine="pyarrow", index=False)
    cols = ["year", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "best_params",
            "min_di_tp_cor_raca", "min_di_group_tp_cor_raca", "min_di_q006", "min_di_group_q006",
            "n_groups_alert_tp_cor_raca", "n_groups_alert_q006"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(out[cols].round(4).to_string(index=False))
    print(f"[SUCESSO] {OUTPUTS_DIR / 'model_comparison.parquet'} — tempo total {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
