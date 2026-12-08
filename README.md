# Escalada da Violência Doméstica em SC: Previsão e Apoio à Decisão com Machine Learning

**Autor:** José Vítor Tessaro de Bortoli  
**Disciplina:** Planejamento e Gestão de Projetos (GCS817) — UFFS Campus Chapecó  
**Versão:** `v1.0.0` (Entrega Final)  
**Aplicação Publicada (Streamlit Cloud):** [Acessar SC Segura ML](https://pgp-violencia-domestica-9g82dfx3xjfjhjgnqdog67.streamlit.app/)

---

## Sobre o Projeto
Solução tecnológica ponta a ponta aplicando **Machine Learning** e **Inteligência Artificial Explicável (XAI/SHAP)** sobre bases públicas da Secretaria de Estado da Segurança Pública de Santa Catarina (SSP/SC) integradas a indicadores demográficos e socioeconômicos do IBGE (Censo 2022). Conduzida sob a *Design Science Research Methodology* (DSRM), o ciclo **CRISP-ML(Q)** e os princípios **Lean Startup**, a ferramenta estima mensalmente a tendência de escalada da violência doméstica nos **295 municípios catarinenses**, apoiando gestores públicos na alocação preventiva de recursos e campanhas.

---

## Funcionalidades da Plataforma (`v1.0.0`)
A aplicação publicada no Streamlit Community Cloud está organizada em três abas voltadas à tomada de decisão orientada por evidências:

1. **Panorama Estadual (Ranking e Priorização):** classifica os 295 municípios catarinenses no recorte mais recente, permitindo filtro por mesorregião, calibração do **Limiar de Alerta (30%–80%)**, visualização da concentração regional e exportação do relatório completo em **CSV**.
2. **Análise Municipal & SHAP (Explicabilidade e Simulação):** realiza a ingestão automática dos dados mais recentes do município selecionado, exibe a série histórica interativa em Plotly (2020–2026), apresenta o gráfico **Waterfall SHAP** (Top 10 fatores de risco) e disponibiliza um **Simulador de Cenários (*What-if*)**.
3. **Auditoria & Qualidade (CRISP-ML(Q)):** expõe dinamicamente o comparativo de desempenho `v1 → v2`, a matriz de confusão em validação temporal estrita, a janela de dados ativa e a importância global dos atributos a partir dos metadados versionados em `/models`.

---

## Evidência de Impacto: Benchmark `v1` vs. `v2` (Split Temporal Estrito)
Para eliminar vazamento de dados futuros (*data leakage*), todos os modelos foram avaliados sob o mesmo particionamento cronológico com corte em **`2024-09-01`** (**14.750** amostras de treino entre `07/2020` e `08/2024`; **6.490** amostras futuras inéditas de teste entre `09/2024` e `06/2026`):

| Modelo Avaliado | Acurácia | Precisão | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_Regressao_Logistica_Baseline` (3 features) | 55,10% | 0,00% | 0,00% | 0,0000 | 0,5101 |
| `v1_Random_Forest_Baseline` (3 features) | 66,39% | 64,50% | 55,94% | 0,5992 | 0,7090 |
| `v2_Regressao_Logistica_Integrada` (16 features) | 70,22% | 67,55% | 64,79% | 0,6614 | 0,7641 |
| **`v2_Random_Forest_Tunado` (16 features, Produção)** | **71,06%** | **67,10%** | **69,77%** | **0,6841** | **0,7788** |
| `v2_Gradient_Boosting_Integrado` (16 features) | 71,57% | 69,19% | 66,13% | 0,6763 | 0,7863 |

* **Ganho direto do modelo em produção (`v2` vs. `v1`):** **+4,67 p.p.** em Acurácia, **+2,60 p.p.** em Precisão, **+13,83 p.p.** em Recall, **+0,0849** em F1-Score e **+0,0698** em ROC-AUC.
* **Matriz de Confusão (`n = 6.490`):** 2.579 Verdadeiros Negativos, 2.033 Verdadeiros Positivos, 997 Falsos Positivos e 881 Falsos Negativos.

---

## Guia Completo de Reprodutibilidade

### Pré-requisitos
* **Python 3.10+** e `pip`
* **Git** (para clonar o repositório localmente)
* Conta Google (opcional, caso deseje reexecutar o pipeline completo no Google Colab)

### 1. Reproduzir o Pipeline de Dados e Modelagem (Google Colab)
1. Acesse a pasta [`/notebooks`](./notebooks) neste repositório e abra o notebook principal de pré-processamento e modelagem no **Google Colab**.
2. Garanta que os datasets de entrada em [`/data`](./data) estejam carregados conforme indicado na primeira célula do notebook.
3. Execute todas as células em sequência (**Ambiente de execução → Executar tudo / Run all**).
4. O pipeline reproduz integralmente a limpeza, a engenharia dos 16 atributos, o *split* temporal (`2024-09-01`), o benchmark `v1 vs. v2` e exporta os artefatos versionados em `/models` (`.joblib` e `metrics_sprint4.json`).

### 2. Executar a Aplicação Web Localmente (Streamlit)
```bash
# 1. Clone o repositório
git clone https://github.com/josedebortoli/pgp-violencia-domestica.git
cd pgp-violencia-domestica

# 2. Crie e ative um ambiente virtual
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Inicie a aplicação Streamlit
streamlit run app.py
```
A interface ficará disponível automaticamente em `http://localhost:8501`.

### 3. Executar a Suíte de Testes Automatizados (`pytest`)
Com o ambiente virtual ativo na raiz do repositório, execute:
```bash
pytest -v
```
A suíte valida automaticamente **testes unitários, de integração e de aceite** (integridade da base consolidada, carregamento dos artefatos `.joblib`, contrato de entrada/saída do modelo e consistência das métricas de auditoria), sendo executada continuamente via **GitHub Actions** (`.github/workflows/`).

---

## Estrutura do Repositório
```text
pgp-violencia-domestica/
├── .github/workflows/   # Integração Contínua (CI) executando pytest automaticamente
├── article/             # Artigo científico completo (padrão SBC / LaTeX + PDF final)
├── data/                # Base consolidada (21.240 registros válidos, 295 municípios, 39 colunas)
├── docs/                # Business Model Canvas (v1 e v2), Validação Lean Startup e Apresentação Final
├── models/              # Artefatos v2 (.joblib) e metadados de auditoria (metrics_sprint4.json)
├── notebooks/           # Notebooks do Google Colab (EDA, pré-processamento e benchmark v1/v2)
├── src/                 # Scripts auxiliares de processamento
├── tests/               # Testes unitários, de integração e de aceite (pytest)
├── app.py               # Aplicação principal publicada no Streamlit Community Cloud
├── requirements.txt     # Dependências fixadas para reprodutibilidade
└── LICENSE              # Licença do projeto
```

---

## Artefatos Principais da Entrega Final
* **Artigo Científico Completo (SBC):** disponível em [`/article`](./article) (incluindo Introdução, Fundamentação, Trabalhos Relacionados, Metodologia, CRISP-ML(Q), Resultados/Discussão/Limitações e Conclusão/Trabalhos Futuros).
* **Documentação de Gestão e Produto:** Business Model Canvas (`v1` e `v2`), relatório de Validação Lean Startup e slides do Pitch Final em [`/docs`](./docs).
* **Fontes de Dados Oficiais:** Secretaria de Estado da Segurança Pública de Santa Catarina ([SSP/SC](https://ssp.sc.gov.br/)) e Instituto Brasileiro de Geografia e Estatística ([IBGE — Censo 2022](https://censo2022.ibge.gov.br/)).
