# Slides da defesa do TCC

Slides (Beamer) da defesa do Trabalho de Conclusão de Curso **"Desenvolvimento de uma Ferramenta de Software para Auditoria Algorítmica e Detecção de Vieses em Modelos Preditivos do ENEM"** (AuditEdu-XAI), do Bacharelado em Sistemas de Informação da UFRPE.

- **Autor:** Roberto Otávio Pereira Leite
- **Orientadora:** Profa. Roberta Macêdo Marques Gouveia
- **Banca:** a orientadora e o Prof. Nicolas Melo de Oliveira (BSI/UFRPE)
- **Defesa:** 17/12/2026, remota (Google Meet)

## Arquivo principal

[`apresentacao_20min.pdf`](apresentacao_20min.pdf): versão de 20 minutos, a apresentada na defesa (29 páginas: 17 slides de fala, 7 de apoio e 5 de plano B com capturas do painel). Os slides seguem a ordem do artigo SBC que serve de base ([`../../artigo_sbc/main.pdf`](../../artigo_sbc/main.pdf)), e cada número tem a origem indicada em comentário `% Fonte:` no código.

- Painel interativo: <https://auditeduxai.streamlit.app/> (pode levar alguns minutos para acordar se estiver hibernando)
- Repositório: <https://github.com/rbrtotavio/audit_edu_xai>

## Como compilar

Requer XeLaTeX (TeX Live ou MiKTeX) com os pacotes `beamer`, `fontspec` (fonte Fira Sans), `babel`, `tikz`, `booktabs` e `qrcode`. Dentro desta pasta:

```bash
# versão de 20 min (29 p.)
xelatex -jobname=apresentacao_20min "\def\FORCARCURTA{}\input{apresentacao}"
xelatex -jobname=apresentacao_20min "\def\FORCARCURTA{}\input{apresentacao}"

# versão estendida, de ~25 min (32 p.; gerada localmente, não versionada)
xelatex apresentacao && xelatex apresentacao
```

Os dois PDFs vêm do mesmo `apresentacao.tex`: a macro `\FORCARCURTA` ativa a versão curta, que omite os slides "Lacuna", "Renda" e "Uso por não especialistas" (o conteúdo é absorvido por outros slides).

## Estrutura

- `apresentacao.tex`: os slides.
- `config.tex`: capa (título, autor, orientadora, banca, data), cores, logos, fonte e escolha da versão curta ou estendida.
- Figuras: lidas de [`../../article/figuras/`](../../article/figuras/) por caminho relativo. As de resultados (`figuras/resultados/`) são geradas a partir dos Parquets em `data/outputs/` por `article/scripts/gerar_resultados.py`; as tabelas vêm de `article/tabelas/`.
