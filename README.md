# ⚖️ AuditEdu-XAI — Auditoria Algorítmica e Explicabilidade em Modelos Preditivos do ENEM

O **AuditEdu-XAI** é uma ferramenta de auditoria algorítmica que detecta e quantifica vieses socioeconômicos e demográficos em modelos de *machine learning* treinados com os microdados do **ENEM** (edições 2019, 2020 e 2021). Ela combina métricas de equidade (*fairness*) com explicabilidade baseada em valores de Shapley (SHAP), e apresenta os resultados em um dashboard interativo em Streamlit.

Trabalho de Conclusão de Curso do Bacharelado em Sistemas de Informação da UFRPE (Departamento de Estatística e Informática), desenvolvido segundo a metodologia *Design Science Research*.

- **Dashboard público:** https://auditeduxai.streamlit.app/ (hiberna após 12 h sem acesso; o primeiro acesso leva alguns segundos)
- **Artigo:** [`artigo_sbc/main.pdf`](artigo_sbc/main.pdf)
- **Slides da defesa (17/12/2026):** [`apresentacao/slides/apresentacao_20min.pdf`](apresentacao/slides/apresentacao_20min.pdf)

---

## 📐 1. Arquitetura

A solução separa um **pipeline offline em lote**, que treina os modelos e pré-calcula todas as métricas, de uma **camada online**, o dashboard, que apenas lê arquivos Parquet estáticos. Nenhum treino, predição ou cálculo de SHAP ocorre em tempo de execução.

```
[Microdados ENEM (CSV, INEP)]
       │  01_etl.py            filtro de absenteísmo (presentes nas 4 provas), leitura em chunks
       ▼
[data/processed/raw_filtered_{ano}.parquet]
       │  02_preprocessing.py  imputação pela moda, NMG, target pela mediana, amostra estratificada de 50.000
       ▼
[data/processed/sampled_{ano}.parquet]
       │  03_trainer.py        XGBoost + GridSearchCV (5 dobras, AUC-ROC), divisão 80/20
       ▼
[models/xgboost_{ano}.joblib]
       │  04–10                auditoria no conjunto de teste, injeção de viés, análises complementares
       ▼
[data/outputs/*.parquet]  ──►  app.py (Streamlit, somente leitura)
```

**Stack:** Python 3.12 · Pandas · PyArrow · NumPy · scikit-learn · XGBoost (TreeSHAP nativo via `pred_contribs`) · SHAP · Streamlit · Plotly · Matplotlib · Joblib · Docker. As métricas de equidade são implementadas no próprio projeto (`src/04_audit_engine.py`).

---

## 🗂️ 2. Estrutura do Repositório

```text
audit_edu_xai/
├── src/                          # Pipeline offline (executar em ordem)
│   ├── 01_etl.py                 # Extração em chunks e filtro de absenteísmo
│   ├── 02_preprocessing.py       # Imputação pela moda, NMG, target e amostragem estratificada
│   ├── 03_trainer.py             # Treino do XGBoost com GridSearchCV (5 dobras)
│   ├── 04_audit_engine.py        # Auditoria no TESTE: DI, TPR/FPR, IC bootstrap, TreeSHAP
│   ├── 05_bias_injection.py      # Validação por injeção controlada de viés (com controle negativo)
│   ├── 06_benchmark_app.py       # Tempo de resposta do dashboard (opção --cpus 2)
│   ├── 07_data_quality.py        # Valores ausentes e robustez da imputação
│   ├── 08_build_manifest.py      # Manifesto SHA-256 dos artefatos (sempre por último)
│   ├── 09_sensitivity_ni.py      # Sensibilidade da imputação: moda vs. categoria "não informado" (2020)
│   └── 10_model_comparison.py    # Comparação com Regressão Logística e Random Forest
├── data/
│   ├── raw/                      # CSVs brutos do ENEM (não versionados; baixar do INEP)
│   ├── processed/                # Populações filtradas e amostras (.parquet)
│   ├── outputs/                  # Métricas de equidade, desempenho, SHAP, injeção e benchmark (.parquet)
│   └── MANIFEST.sha256           # Hashes SHA-256 de todos os artefatos
├── models/                       # Pipelines XGBoost serializados (.joblib)
├── app.py                        # Dashboard Streamlit (só lê data/outputs/*.parquet)
├── artigo_sbc/                   # Artigo no modelo SBC (texto principal do TCC) e PDF compilado
├── apresentacao/slides/          # Slides da defesa (Beamer/XeLaTeX) e PDF da versão apresentada
├── article/                      # Versão em monografia (abnTeX2, não mais mantida); tabelas e figuras geradas
│   └── scripts/gerar_resultados.py  # Gera article/tabelas/*.tex e article/figuras/resultados/* a partir dos Parquets
├── requirements.txt              # Dependências do dashboard (Streamlit Cloud e Docker)
├── requirements-pipeline.txt     # Dependências do pipeline (inclui requirements.txt)
├── Dockerfile / .dockerignore    # Imagem multi-stage da camada online
├── .github/workflows/docker.yml  # CI: build, health check e teste do app dentro do contêiner
└── LICENSE                       # MIT
```

As tabelas (`article/tabelas/tab_*.tex`) e as figuras de resultados (`article/figuras/resultados/fig_*`) são **geradas** por `article/scripts/gerar_resultados.py` e não devem ser editadas à mão; o artigo em `artigo_sbc/` as reutiliza. Todo número citado no texto vem dos Parquets de `data/outputs/`.

---

## 📋 3. Contrato de Dados e Parâmetros

| Coluna | Papel | Domínio / regra |
| :--- | :--- | :--- |
| `TP_PRESENCA_CN/CH/LC/MT` | Filtro | Mantidos apenas os presentes nas 4 provas (`= 1`) |
| `NU_NOTA_CN/CH/LC/MT/REDACAO` | Construção do target | NMG = média aritmética das 5 notas |
| `TP_COR_RACA` | **Atributo protegido** + feature | 0 Não declarado · 1 Branca · 2 Preta · 3 Parda · 4 Amarela · 5 Indígena |
| `Q006` | **Atributo protegido** + feature | Renda familiar, faixas A (nenhuma) a Q |
| `Q001` / `Q002` | Feature | Escolaridade do pai / da mãe |
| `Q024` / `Q025` | Feature | Computador / acesso à internet na residência |

| Parâmetro | Valor |
| :--- | :--- |
| Target | `NMG >= mediana` da população filtrada do ano |
| Imputação | Moda de cada coluna categórica |
| Amostragem | 50.000 por ano, estratificada por `TP_COR_RACA` |
| Treino / teste | 80% / 20%, estratificado pelo target |
| Modelo | `XGBClassifier` em `Pipeline` com `OneHotEncoder(handle_unknown="ignore")` |
| Grade | `n_estimators {50,100}`, `max_depth {3,5}`, `learning_rate {0.05,0.1}` |
| Semente | `42` em todas as etapas aleatórias |

---

## 📊 4. Métricas de Auditoria

Todas as métricas de equidade e os valores SHAP são calculados **apenas no conjunto de teste** (20%).

- **Taxa de seleção:** `P(ŷ = 1 | G = g)`.
- **Disparate Impact (DI):** razão entre a taxa de seleção do subgrupo e a do subgrupo de **maior** taxa (referência). **DI < 0,80** dispara alerta de viés (regra dos 4/5, EEOC).
- **Equal Opportunity / Equalized Odds:** TPR e FPR por subgrupo.
- **DI dos rótulos e amplificação:** o DI calculado sobre os rótulos reais mede o viés já presente nos dados; `amplificação = DI do modelo − DI dos rótulos` (negativa ⇒ o modelo amplia a disparidade).
- **Intervalos de confiança:** bootstrap do teste (B = 2000), com a probabilidade de o DI ficar abaixo de 0,80.
- **SHAP:** TreeSHAP nativo do XGBoost (escala log-odds); importância global (média de |φ|) e explicações locais (waterfall).
- **Injeção de viés:** rebaixamento de 10%, 25% e 50% dos rótulos positivos de treino dos grupos Parda e Indígena, comparado a um controle com o mesmo número de rebaixamentos aleatórios (5 repetições por cenário).

---

## 🚀 5. Como Executar

### 5.1 Ambiente

```bash
python -m venv venv                 # Python 3.12
source venv/bin/activate            # Linux / macOS
.\venv\Scripts\activate             # Windows (PowerShell)

pip install -r requirements-pipeline.txt   # pipeline + dashboard
# ou apenas o dashboard:
pip install -r requirements.txt
```

### 5.2 Dashboard

Os Parquets já estão versionados; o dashboard roda sem executar o pipeline:

```bash
streamlit run app.py                # http://localhost:8501
```

### 5.3 Pipeline offline (reprodução completa)

Baixe os microdados do ENEM 2019, 2020 e 2021 no portal do INEP e salve-os como `data/raw/MICRODADOS_ENEM_{ano}.csv` (separador `;`, codificação `latin1`). Depois, execute em ordem:

```bash
python src/01_etl.py
python src/02_preprocessing.py
python src/03_trainer.py
python src/04_audit_engine.py
python src/05_bias_injection.py
python src/06_benchmark_app.py            # e, opcionalmente: --cpus 2
python src/07_data_quality.py
python src/09_sensitivity_ni.py
python src/10_model_comparison.py
python src/08_build_manifest.py           # sempre por último
python article/scripts/gerar_resultados.py   # regenera tabelas e figuras do texto
```

Para conferir a integridade dos artefatos versionados contra o manifesto (Linux/macOS/Git Bash; as linhas dos CSVs brutos falham se eles não tiverem sido baixados):

```bash
sha256sum -c data/MANIFEST.sha256
```

---

## ☁️ 6. Implantação

### 6.1 Streamlit Community Cloud

O app público é servido diretamente deste repositório: arquivo principal `app.py`, **Python 3.12** (o `numpy==1.26.4` fixado não tem *wheels* para versões mais novas). O Cloud instala apenas `requirements.txt` e lê os Parquets de `data/outputs/`.

### 6.2 Docker

O `Dockerfile` é multi-stage, roda como usuário não-root e expõe a porta `7860`. O `.dockerignore` é uma lista de permissão: só `app.py`, `requirements.txt` e `data/outputs/` entram no contexto de build.

```bash
docker build -t audit-edu-xai .
docker run --cpus=2 -p 7860:7860 audit-edu-xai   # http://localhost:7860
```

A cada mudança em `Dockerfile`, `requirements.txt`, `app.py` ou `data/outputs/`, o workflow `.github/workflows/docker.yml` constrói a imagem, sobe o contêiner com 2 CPUs, verifica o *health check* e executa o app (AppTest) dentro dele. O pipeline offline não roda no contêiner nem no Cloud.

---

## 📄 Licença

O código está sob a licença [MIT](LICENSE). Os microdados do ENEM são públicos e disponibilizados pelo INEP. Os logotipos institucionais (UFRPE/BSI) e o modelo de artigo da SBC pertencem aos respectivos titulares e não estão cobertos pela licença.
