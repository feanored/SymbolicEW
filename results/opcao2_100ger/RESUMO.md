# Opção 2 (100 gerações, max_evaluations = 1e9)

14 estimadores retreinados com generations = 100 e max_evaluations = 1e9 no LHS de hoje (train_lhc_hoje.parquet). Σ montada a partir de 4 σ + 6 cov e regularizada por autovalores.

Matrizes Σ que precisaram de correção: **73.0%**; correlação implícita |ρ| > 1 em Hα–Hβ: **53.4%**.

## Plano BPT (200 realizações, média ± DP)

| Métrica | Modelo, amostra inteira | Modelo, metade | Ruído (metade A vs B) | z |
|---|---|---|---|---|
| KS-2D | 0.1058 ± 0.0092 | 0.1069 ± 0.0096 | 0.0399 ± 0.0089 | 7.5 |
| D_KL | 0.6182 ± 0.0163 | 0.8954 ± 0.0291 | 0.5347 ± 0.0192 | 18.7 |
| Energia | 0.0030 ± 0.0012 | 0.0032 ± 0.0013 | -0.0001 ± 0.0006 | 5.4 |
| Wasserstein W1 | 0.1041 ± 0.0127 | 0.1021 ± 0.0130 | 0.0764 ± 0.0115 | 2.2 |

z = quantos desvios-padrão do ruído o modelo fica acima do ruído (0 seria indistinguível de dados reais).

Permutações (rejeições de H0 a 5% em 10 realizações): energia 2/10 (n=250), 5/10 (n=500), 10/10 (n=1000); Wasserstein 5/10 (n=250).

## Marginais (média das realizações)

| Linha | D_KS | χ²/ν |
|---|---|---|
| [NII] | 0.0180 | 2.06 |
| Hα | 0.0229 | 3.85 |
| [OIII] | 0.0421 | 12.23 |
| Hβ | 0.0191 | 3.03 |

## Arquivos

- `PARAGRAFOS_ARTIGO.md` + `referencias_novas.bib`: para colar no artigo.
- `fig_bpt_kde_diff_mediana.png` (Fig. 3), `fig_modelo_vs_nulo.png` (Fig. 5), `fig_marginais_mediana.png`, `fig_bpt_cores_azmass_mediana.png`: realização mediana.
- `operon/`: modelos treinados. `dados/`: configuração, dados brutos e logs.
- `fig_curva_geracoes.png`: R² de treino e validação vs nº de gerações e tempo de treino (justifica as 100 gerações; gerada por `dados/fig_curva_geracoes.py`).
