# SymbolicEW 🔭

> **Regressão Simbólica aplicada às Larguras Equivalentes de Linhas de Emissão de Galáxias**

[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)

---

## 📖 Visão Geral

**SymbolicEW** contém o código, os modelos treinados e os resultados do artigo *Symbolic regression of galaxy emission-line equivalent widths with multivariate normal modeling* (Massino & Sodré Jr., Astronomy and Computing, em revisão).

As larguras equivalentes (EW) de **[NII]6584**, **Hα**, **[OIII]5007** e **Hβ** de ~125 mil galáxias SDSS/GALEX com z < 0,1 são modeladas como uma **normal multivariada condicional** às seis propriedades de população estelar do STARLIGHT (idades e metalicidades ponderadas por fluxo e por massa, massa estelar e A_V). O vetor de médias e o **fator de Cholesky** da matriz de covariância são funções simbólicas das entradas, obtidas com o **Operon** a partir de momentos locais calculados nas células de um Latin Hypercube Sample. O resultado são 14 equações fechadas que sorteiam as quatro EWs de uma galáxia em ~1,4 µs.

---

## 🗂️ Estrutura do Projeto
```
SymbolicEW/
│
├── dados/
│   ├── ariel_completo.csv.gz            # Catálogo original (entrada do 1-DataPrep)
│   └── ariel_limpo_log10.csv.gz         # Amostra limpa usada em todo o artigo
│
├── results/
│   ├── opcao3_cholesky_100ger/          # MODELO FINAL DO ARTIGO
│   │   ├── operon/                      #   14 estimadores (pickles do pyoperon)
│   │   ├── dados/                       #   LHS de treino, realizações, tabelas e dados de cada análise
│   │   │   └── simplificacao/           #   equações simplificadas e constantes (Tabelas 3 a 5 e 12 a 14)
│   │   ├── sementes/                    #   estimadores e análise das 5 sementes evolutivas
│   │   └── fig_*.png                    #   figuras do artigo
│   ├── opcao2_100ger/                   # Treino das 4 equações das médias (copiadas para a opção 3)
│   │                                    #   e curva de gerações das médias (Fig. 1)
│   ├── opcao1_modelos_atuais/           # Resumo da primeira versão (referência do I-ComparaOpcoes)
│   ├── COMPARACAO_OPCOES.{md,xlsx}      # Comparação das parametrizações da covariância
│   ├── compare_sr/                      # Benchmark preliminar e ajuste independente (Apêndice B)
│   └── operon/, by_bic/, pysr/, ...     # Primeira versão (estratégias univariada e multivariada,
│                                        #   notebooks 3 e 4): modelos, amostras, figuras e equações
│
├── 1-DataPrep.ipynb                     # Limpeza e pré-processamento dos dados
├── 2-Analysis.ipynb                     # Análise exploratória, diagramas BPT e WHAN, correlações
├── 3-Modelagem univariada.ipynb         # Primeira versão: normal 4D com uma feature por vez
├── 4-Modelagem multivariada.ipynb       # Primeira versão: normal 4D com as seis features
│
├── A-CompareSR.py          # Benchmark preliminar RF × Operon × PySR e ajuste independente (Apêndice B)
├── G-AnaliseEnxuta.py      # Análise do modelo final: 200 realizações, referência split-half (Figs. 4 e 8)
├── H-OperonCholesky.py     # Treino dos 10 estimadores do fator de Cholesky
├── I-ComparaOpcoes.py      # Comparação lado a lado das opções de modelo (lê os resumo.json do G)
├── J-SimplificaSympy.py    # Simplificação algébrica das equações (Tabelas 3 a 5 e 12 a 14)
├── K-FiguraAjusteIndependente.py  # BPT do ajuste independente por alvo (Fig. 7, Apêndice B)
├── L-CorrelacoesOcupacao.py       # Correlações globais e condicionais e frações do BPT (Fig. 2, Tabelas 8 e 9)
├── M-SementesOperon.py     # Sensibilidade à semente evolutiva, 5 sementes (Tabela 10)
├── N-Ablacoes.py           # Ablações da covariância: diagonal, constante e determinística (Tabela 11, Fig. 6)
├── O-TempoInferencia.py    # Tempo de inferência para 10^6 galáxias (equações vs Random Forest)
├── P-Calibracao.py         # Acurácia por galáxia e calibração probabilística (Fig. 5)
├── Q-WhanBalmer.py         # Diagrama WHAN e decremento de Balmer (Fig. 9, Apêndice D)
├── R-FiguraBPT.py          # Fig. 3: validação e amostras lado a lado e mapa de diferença
├── S-SensibilidadeK.py     # Ruído e sensibilidade a k dos momentos locais do LHS (Seção 5.1)
│
├── metricas_plots.py       # Funções compartilhadas: LHS, métricas, histogramas, BPT, WHAN
├── Dockerfile              # Ambiente Conda reprodutível com JupyterLab
├── requirements.txt        # Dependências Python
├── CITATION.cff, .zenodo.json      # Metadados de citação e do arquivo no Zenodo
└── LICENSE
```

---

## ⚙️ Instalação

### Via Docker (recomendado)

O ambiente completo é encapsulado em uma imagem Miniconda com Python 3.14 e todas as dependências instaladas.
```bash
docker build -t symbolicew .
docker run -it --rm -p 8888:8888 -v $(pwd):/workspace symbolicew
```

Acesse o JupyterLab em `http://localhost:8888` com o token padrão `capeta` (configurável via `--build-arg TOKEN=seu_token`).

### Via pip (ambiente local)
```bash
git clone https://github.com/feanored/SymbolicEW.git
cd SymbolicEW
pip install -r requirements.txt
```

> ⚠️ O **PySR** requer Julia. Na primeira execução, instalará automaticamente Julia e dependências via `juliacall`.
> O **pyoperon** pode requerer instalação manual dependendo do sistema operacional: consulte [heal-research/operon](https://github.com/heal-research/operon).

---

## 🚀 Como reproduzir o artigo

1. `1-DataPrep.ipynb`: gera `dados/ariel_limpo_log10.csv.gz`; a divisão treino/validação (75/25, `random_state=4321`) é refeita em cada script.
2. Estimadores: as 4 médias foram treinadas em `results/opcao2_100ger` (`dados/retreinar.py`) e copiadas para `results/opcao3_cholesky_100ger/operon`; os 10 elementos do fator de Cholesky são treinados por `python H-OperonCholesky.py`. Os 14 pickles já estão no repositório, então não é preciso retreinar.
3. `python G-AnaliseEnxuta.py results/opcao3_cholesky_100ger`: 200 realizações, referência split-half, testes de permutação e figuras.
4. Análises da revisão, independentes entre si: `J` (simplificação), `L` (correlações e frações), `M` (sementes; `python M-SementesOperon.py --analise` só reanalisa), `N` (ablações), `O` (tempo de inferência), `P` (calibração), `Q` (WHAN e Balmer), `R` (Fig. 3) e `S` (sensibilidade a k).
5. Fig. 1 (número de gerações): `python results/opcao3_cholesky_100ger/dados/fig_curva_geracoes.py`.
6. Apêndice B: `python A-CompareSR.py` (benchmark) e `python K-FiguraAjusteIndependente.py`.

As figuras e tabelas do modelo final são gravadas em `results/opcao3_cholesky_100ger/` (figuras `fig_*.png`, dados em `dados/<análise>/`).

---

## 📦 Dependências Principais
```
pyoperon==0.6.1
pysr==1.5.10
numpy
pandas
matplotlib
scikit-learn
sympy
tqdm
jupyterlab
```

---

## 📄 Licença

Este projeto está licenciado sob a **GNU General Public License v3.0**. Veja o arquivo [LICENSE](LICENSE) para detalhes.

---

## 👤 Autor

**Eduardo Galvani Massino** · [github.com/feanored](https://github.com/feanored)