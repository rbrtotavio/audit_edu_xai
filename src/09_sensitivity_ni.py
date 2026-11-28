"""
Análise de sensibilidade da imputação (edição 2020): moda vs. categoria "NI".

Motivação: em 2020, 27.377 participantes presentes (1,06% da população filtrada) não
responderam a NENHUMA das cinco questões do questionário usadas pelo modelo (Q001, Q002,
Q006, Q024, Q025; ver data_quality.parquet). Na análise principal (02_preprocessing.py)
esses valores são imputados pela moda (Q006=B, Q001=E, Q002=E, Q024=A, Q025=B). Esta
análise complementar NÃO altera a principal: ela reconstrói a amostra com a variante
"NI" (não informado) — o valor ausente vira uma categoria própria em cada coluna do
questionário — e mede o efeito sobre o desempenho e a equidade.

Protocolo (tudo com random_state=42):
  1. Lê raw_filtered_2020.parquet e repete EXATAMENTE os passos de 02_preprocessing.py
     (NMG, target pela mediana da população filtrada, amostragem de 50.000 estratificada
     por TP_COR_RACA). TP_COR_RACA não tem nulos e não é alterada. A amostragem só depende
     de TP_COR_RACA, de n e da semente, logo as linhas amostradas são as mesmas nas duas
     variantes. Isso é CONFERIDO: a variante "moda" reconstruída aqui tem de ser idêntica
     a sampled_2020.parquet, e a variante "NI" tem de coincidir com ela em NMG, target,
     TP_COR_RACA e em todas as respostas não nulas.
  2. Reproduz o split 80/20 de 03_trainer.py / 04_audit_engine.py (stratify=y,
     random_state=42). Como y é o mesmo, o teste é o mesmo conjunto de linhas (CONFERIDO
     pelos índices).
  3. Modelo: clone() do pipeline de produção models/xgboost_2020.joblib (mesmos
     hiperparâmetros: n_estimators=100, max_depth=3, learning_rate=0.1), treinado no
     treino da variante. SEM novo GridSearch, para isolar o efeito da imputação (mesma
     escolha de 05_bias_injection.py). Como controle, o mesmo clone é treinado na variante
     "moda" e deve reproduzir as métricas de model_metrics_2020.parquet.
  4. Auditoria no TESTE com calculate_fairness_metrics de 04_audit_engine.py, incluindo
     os IC95 por bootstrap (B=2000, default_rng(42)), para TP_COR_RACA e Q006. O grupo
     "NI" aparece em Q006 e é reportado; a referência continua sendo escolhida pela regra
     padrão (subgrupo de maior taxa de seleção).
  5. Opcional (subamostra respondente): métricas da variante "NI" recalculadas excluindo
     do teste os participantes NI (sem bootstrap), para separar o efeito sobre quem
     respondeu do efeito do próprio grupo NI.

Saídas:
  data/outputs/sensitivity_ni_fairness_2020.parquet  — esquema de fairness_metrics +
      coluna `imputation` ("moda" | "ni"); as linhas "moda" são cópia do Parquet principal.
  data/outputs/sensitivity_ni_summary_2020.parquet   — formato longo, ver build_summary().
"""
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "data" / "outputs"


def _load(name: str, filename: str):
    spec = spec_from_file_location(name, Path(__file__).resolve().parent / filename)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = _load("preprocessing", "02_preprocessing.py")
audit_engine = _load("audit_engine", "04_audit_engine.py")

YEAR = 2020
FEATURE_COLS = audit_engine.FEATURE_COLS
TARGET_COL = audit_engine.TARGET_COL
TEST_SIZE = audit_engine.TEST_SIZE
RANDOM_STATE = audit_engine.RANDOM_STATE
BOOTSTRAP_B = audit_engine.BOOTSTRAP_B
DI_THRESHOLD = audit_engine.DI_THRESHOLD
QUESTIONNAIRE_COLS = ["Q001", "Q002", "Q006", "Q024", "Q025"]
NI_LABEL = "NI"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_variant_samples(year: int = YEAR):
    """
    Reconstrói, a partir de raw_filtered_{ano}.parquet, a amostra das duas variantes,
    com os mesmos passos de 02_preprocessing.py. Devolve (df_moda, df_ni, ni_mask), em
    que ni_mask marca as linhas sem NENHUMA resposta às 5 questões.
    """
    df = pd.read_parquet(PROCESSED_DATA_DIR / f"raw_filtered_{year}.parquet")
    print(f"População filtrada: {len(df):,} registros")

    raw_null = df[QUESTIONNAIRE_COLS].isna()
    n_all_null_pop = int(raw_null.all(axis=1).sum())
    n_any_null_pop = int(raw_null.any(axis=1).sum())

    df_moda = df.copy()
    df_ni = df
    for col in prep.CATEGORICAL_COLS:
        mode_val = df_moda[col].mode(dropna=True)[0]
        df_moda[col] = df_moda[col].fillna(mode_val).astype("category")
        if col in QUESTIONNAIRE_COLS:
            df_ni[col] = df_ni[col].fillna(NI_LABEL).astype("category")
        else:
            if df_ni[col].isna().any():
                raise ValueError(f"{col} tem nulos; a variante NI só altera o questionário.")
            df_ni[col] = df_ni[col].astype("category")
    df_ni["_all_null"] = raw_null.all(axis=1).to_numpy()
    df_ni["_any_null"] = raw_null.any(axis=1).to_numpy()
    del raw_null

    # sampled_{ano}.parquet guarda TP_COR_RACA como int64 (sem nulos, a imputação não a
    # altera); mantemos o mesmo dtype para que o OneHotEncoder receba entradas idênticas.
    for frame in (df_moda, df_ni):
        frame["TP_COR_RACA"] = frame["TP_COR_RACA"].astype("int64")
    for frame in (df_moda, df_ni):
        frame["NMG"] = frame[prep.GRADE_COLS].mean(axis=1).astype("float32")
        median_nmg = float(frame["NMG"].median())
        frame["target"] = (frame["NMG"] >= median_nmg).astype("uint8")
    print(f"Mediana da NMG: {median_nmg:.2f}")

    # Amostragem estratificada idêntica à de 02 (a mesma chamada sobre as duas variantes)
    samples = []
    for frame in (df_moda, df_ni):
        s, _ = train_test_split(frame, train_size=prep.SAMPLE_SIZE, stratify=frame[prep.STRATA_COL],
                                random_state=prep.RANDOM_STATE, shuffle=True)
        samples.append(s)
    s_moda, s_ni = samples
    if not s_moda.index.equals(s_ni.index):
        raise AssertionError("As duas variantes amostraram linhas diferentes da população.")
    pop_index = s_moda.index.to_numpy()
    s_moda = s_moda.reset_index(drop=True)
    s_ni = s_ni.reset_index(drop=True)
    flags = s_ni[["_all_null", "_any_null"]].copy()
    s_ni = s_ni.drop(columns=["_all_null", "_any_null"])
    return s_moda, s_ni, flags, pop_index, n_all_null_pop, n_any_null_pop, len(df)


def verify_samples(s_moda: pd.DataFrame, s_ni: pd.DataFrame) -> None:
    """Confere que a reconstrução reproduz a amostra principal e que só mudam os nulos."""
    main = pd.read_parquet(PROCESSED_DATA_DIR / f"sampled_{YEAR}.parquet")
    pd.testing.assert_frame_equal(s_moda, main)  # dtype, categorias e valores
    for col in ["TP_COR_RACA", "NMG", "target"] + prep.GRADE_COLS:
        if not np.array_equal(s_ni[col].to_numpy(), main[col].to_numpy()):
            raise AssertionError(f"Coluna {col} difere entre as variantes.")
    for col in QUESTIONNAIRE_COLS:
        ni_vals = s_ni[col].astype(str).to_numpy()
        main_vals = main[col].astype(str).to_numpy()
        answered = ni_vals != NI_LABEL
        if not np.array_equal(ni_vals[answered], main_vals[answered]):
            raise AssertionError(f"Respostas não nulas de {col} diferem entre as variantes.")
    print("[OK] Amostra 'moda' reconstruída == sampled_2020.parquet; mesma NMG/target/linhas na variante NI.")


def split(df: pd.DataFrame):
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def evaluate(pipeline, X_test, y_test, bootstrap_b: int):
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(X_test)
    y_pred = classifier.predict(X_trans)
    y_proba = classifier.predict_proba(X_trans)[:, 1]
    contribs = classifier.get_booster().predict(
        audit_engine.xgb.DMatrix(X_trans, feature_names=list(preprocessor.get_feature_names_out())),
        pred_contribs=True,
    )
    base_val = float(contribs[0, -1])
    model_metrics = audit_engine.calculate_model_metrics(
        y_test.to_numpy(), y_pred, y_proba, pipeline, YEAR, base_val)
    df_eval = X_test.copy()
    df_eval["y_true"] = y_test.to_numpy()
    df_eval["y_pred"] = y_pred
    fairness = audit_engine.calculate_fairness_metrics(df_eval, YEAR, bootstrap_b=bootstrap_b)
    return model_metrics, fairness, y_pred, y_proba


def ni_counts(flags: pd.DataFrame, race: pd.Series, idx_train, idx_test) -> pd.DataFrame:
    """Contagens de participantes NI (todas as 5 questões nulas) por partição e raça/cor."""
    rows = []
    parts = {"sample": flags.index, "train": idx_train, "test": idx_test}
    race_lbl = race.map(audit_engine.normalize_group_label).astype(str)
    for part, idx in parts.items():
        f = flags.loc[idx]
        r = race_lbl.loc[idx]
        groups = [("all", slice(None))] + [(g, (r == g).to_numpy()) for g in sorted(r.unique())]
        for g, m in groups:
            ff = f[m] if not isinstance(m, slice) else f
            rows.append({
                "partition": part, "race_group": g, "n_rows": int(len(ff)),
                "n_ni_all_questions": int(ff["_all_null"].sum()),
                "n_any_question_null": int(ff["_any_null"].sum()),
            })
    out = pd.DataFrame(rows)
    out["ni_share"] = out["n_ni_all_questions"] / out["n_rows"]
    return out


def build_summary(perf: dict, counts: pd.DataFrame, fair: pd.DataFrame,
                  pop_all_null: int, pop_any_null: int, n_pop: int) -> pd.DataFrame:
    """
    Resumo em formato LONGO. Colunas: year, section, imputation, eval_subset,
    protected_attribute, group, partition, metric, value (float), value_str (texto,
    para referências e estados de alerta).
    section ∈ {performance, ni_counts, fairness_delta, reference}.
    """
    recs = []

    def add(section, metric, value=np.nan, value_str=None, **kw):
        base = {"year": YEAR, "section": section, "imputation": None, "eval_subset": None,
                "protected_attribute": None, "group": None, "partition": None}
        base.update(kw)
        base.update({"metric": metric, "value": float(value) if value is not None else np.nan,
                     "value_str": value_str})
        recs.append(base)

    for (imp, subset), mm in perf.items():
        for m in METRICS + ["n_test"]:
            add("performance", m, mm[m], imputation=imp, eval_subset=subset)
    for (imp_a, imp_b) in [("moda", "ni")]:
        for m in METRICS:
            add("performance", f"{m}_delta_ni_minus_moda",
                perf[(imp_b, "full_test")][m] - perf[(imp_a, "full_test")][m],
                imputation="ni-moda", eval_subset="full_test")

    add("ni_counts", "n_ni_all_questions", pop_all_null, partition="population", group="all")
    add("ni_counts", "n_any_question_null", pop_any_null, partition="population", group="all")
    add("ni_counts", "n_rows", n_pop, partition="population", group="all")
    for _, r in counts.iterrows():
        for m in ["n_rows", "n_ni_all_questions", "n_any_question_null", "ni_share"]:
            add("ni_counts", m, r[m], partition=r["partition"], group=r["race_group"])

    key = ["protected_attribute", "group"]
    moda = fair[fair["imputation"] == "moda"].set_index(key)
    ni = fair[fair["imputation"] == "ni"].set_index(key)
    for k in ni.index.union(moda.index):
        attr, grp = k
        in_m, in_n = k in moda.index, k in ni.index
        di_m = moda.loc[k, "disparate_impact"] if in_m else np.nan
        di_n = ni.loc[k, "disparate_impact"] if in_n else np.nan
        al_m = bool(moda.loc[k, "alert_di_low"]) if in_m else None
        al_n = bool(ni.loc[k, "alert_di_low"]) if in_n else None
        common = dict(protected_attribute=attr, group=grp, eval_subset="full_test")
        add("fairness_delta", "di_moda", di_m, **common)
        add("fairness_delta", "di_ni", di_n, **common)
        add("fairness_delta", "di_delta_ni_minus_moda", di_n - di_m, **common)
        for col in ["tpr", "fpr", "label_disparate_impact", "di_amplification"]:
            vm = moda.loc[k, col] if in_m else np.nan
            vn = ni.loc[k, col] if in_n else np.nan
            add("fairness_delta", f"{col}_delta_ni_minus_moda", vn - vm, **common)
        add("fairness_delta", "alert_moda", np.nan if al_m is None else float(al_m),
            value_str=None if al_m is None else str(al_m), **common)
        add("fairness_delta", "alert_ni", np.nan if al_n is None else float(al_n),
            value_str=None if al_n is None else str(al_n), **common)
        changed = (al_m is not None and al_n is not None and al_m != al_n)
        add("fairness_delta", "alert_changed", float(changed), value_str=str(changed), **common)
        for imp, frame, present in [("moda", moda, in_m), ("ni", ni, in_n)]:
            if present:
                add("fairness_delta", f"p_di_below_threshold_{imp}",
                    frame.loc[k, "p_di_below_threshold"], **common)
                add("fairness_delta", f"di_ci_low_{imp}", frame.loc[k, "di_ci_low"], **common)
                add("fairness_delta", f"di_ci_high_{imp}", frame.loc[k, "di_ci_high"], **common)

    for attr in fair["protected_attribute"].unique():
        for imp in ["moda", "ni", "moda_respondents", "ni_respondents"]:
            sub = fair[(fair["imputation"] == imp) & (fair["protected_attribute"] == attr)]
            if sub.empty:
                continue
            add("reference", "reference_group", np.nan, value_str=str(sub["reference_group"].iloc[0]),
                imputation=imp, protected_attribute=attr)
            add("reference", "reference_selection_rate", sub["reference_selection_rate"].iloc[0],
                imputation=imp, protected_attribute=attr)
    return pd.DataFrame(recs)


def main() -> None:
    t0 = time.perf_counter()
    s_moda, s_ni, flags, pop_index, pop_all_null, pop_any_null, n_pop = build_variant_samples()
    verify_samples(s_moda, s_ni)

    Xm_tr, Xm_te, ym_tr, ym_te = split(s_moda)
    Xn_tr, Xn_te, yn_tr, yn_te = split(s_ni)
    if not (Xm_te.index.equals(Xn_te.index) and Xm_tr.index.equals(Xn_tr.index)):
        raise AssertionError("O split treino/teste difere entre as variantes.")
    X_main_test, _ = audit_engine.reproduce_test_split(pd.read_parquet(
        PROCESSED_DATA_DIR / f"sampled_{YEAR}.parquet"))
    if not X_main_test.index.equals(Xn_te.index):
        raise AssertionError("O teste da variante difere do teste de 04_audit_engine.py.")
    print(f"[OK] Mesmo split: treino {len(Xn_tr):,} / teste {len(Xn_te):,} linhas (índices idênticos).")

    template = clone(joblib.load(MODELS_DIR / f"xgboost_{YEAR}.joblib"))

    # Controle: o clone treinado na variante "moda" deve reproduzir o modelo de produção
    mm_moda_retrain, _, _, _ = evaluate(clone(template).fit(Xm_tr, ym_tr), Xm_te, ym_te, 0)
    main_metrics = pd.read_parquet(OUTPUTS_DIR / f"model_metrics_{YEAR}.parquet").iloc[0]
    max_diff = max(abs(float(mm_moda_retrain.iloc[0][m]) - float(main_metrics[m])) for m in METRICS)
    print(f"[{'OK' if max_diff < 1e-12 else 'AVISO'}] Clone retreinado na moda vs. produção: "
          f"maior |delta métrica| = {max_diff:.2e}")

    model_ni = clone(template).fit(Xn_tr, yn_tr)
    mm_ni, fair_ni, y_pred_ni, y_proba_ni = evaluate(model_ni, Xn_te, yn_te, BOOTSTRAP_B)

    # Subamostra respondente (exclui do teste os NI), sem bootstrap
    resp = ~flags.loc[Xn_te.index, "_all_null"].to_numpy()
    mm_resp_ni, fair_resp_ni, _, _ = evaluate(model_ni, Xn_te[resp], yn_te[resp], 0)
    prod = joblib.load(MODELS_DIR / f"xgboost_{YEAR}.joblib")
    mm_resp_moda, fair_resp_moda, _, _ = evaluate(prod, Xm_te[resp], ym_te[resp], 0)

    # Linhas da moda: cópia do Parquet principal
    fair_moda = pd.read_parquet(OUTPUTS_DIR / f"fairness_metrics_{YEAR}.parquet")
    fair_moda = fair_moda.copy()
    fair_moda["imputation"] = "moda"
    fair_moda["eval_subset"] = "full_test"
    fair_ni["imputation"] = "ni"
    fair_ni["eval_subset"] = "full_test"
    fair_resp_ni["imputation"] = "ni_respondents"
    fair_resp_ni["eval_subset"] = "respondents_only"
    fair_resp_moda["imputation"] = "moda_respondents"
    fair_resp_moda["eval_subset"] = "respondents_only"
    fair = pd.concat([fair_moda, fair_ni, fair_resp_moda, fair_resp_ni], ignore_index=True)
    fair = fair[list(fair_moda.columns)]

    perf = {
        ("moda", "full_test"): main_metrics,
        ("ni", "full_test"): mm_ni.iloc[0],
        ("moda", "respondents_only"): mm_resp_moda.iloc[0],
        ("ni", "respondents_only"): mm_resp_ni.iloc[0],
    }
    counts = ni_counts(flags, s_ni["TP_COR_RACA"], Xn_tr.index, Xn_te.index)
    summary = build_summary(perf, counts, fair, pop_all_null, pop_any_null, n_pop)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    fair.to_parquet(OUTPUTS_DIR / f"sensitivity_ni_fairness_{YEAR}.parquet", engine="pyarrow", index=False)
    summary.to_parquet(OUTPUTS_DIR / f"sensitivity_ni_summary_{YEAR}.parquet", engine="pyarrow", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nDesempenho no teste:")
        print(pd.DataFrame({f"{k[0]}|{k[1]}": {m: float(v[m]) for m in METRICS + ["n_test"]}
                            for k, v in perf.items()}).round(4).to_string())
        print("\nContagens NI (todas as 5 questões nulas):")
        print(counts.to_string(index=False))
        cols = ["imputation", "protected_attribute", "group", "total_count", "reference_group",
                "disparate_impact", "alert_di_low", "di_ci_low", "di_ci_high", "p_di_below_threshold"]
        print("\nFairness (teste completo):")
        print(fair[fair["eval_subset"] == "full_test"][cols].round(4).to_string(index=False))
    print(f"\n[SUCESSO] {OUTPUTS_DIR / f'sensitivity_ni_fairness_{YEAR}.parquet'}")
    print(f"[SUCESSO] {OUTPUTS_DIR / f'sensitivity_ni_summary_{YEAR}.parquet'}")
    print(f"Tempo total: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
