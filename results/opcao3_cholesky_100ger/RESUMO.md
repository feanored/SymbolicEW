# Opção 3 (Cholesky + 100 gerações)

4 médias (iguais à opção 2) + 10 estimadores do fator de Cholesky (log L_ii e L_ij), 100 gerações, max_evaluations = 1e9, momentos das células com ddof = 1. Σ = L Lᵀ sempre positiva definida, sem regularização.

Matrizes Σ que precisaram de correção: **0.0%**; correlação implícita |ρ| > 1 em Hα–Hβ: **0.0%**.

## Plano BPT (200 realizações, média ± DP)

| Métrica | Modelo, amostra inteira | Modelo, metade | Ruído (metade A vs B) | z |
|---|---|---|---|---|
| KS-2D | 0.1110 ± 0.0102 | 0.1109 ± 0.0100 | 0.0399 ± 0.0089 | 7.9 |
| D_KL | 0.5070 ± 0.0108 | 0.7762 ± 0.0248 | 0.5347 ± 0.0192 | 12.6 |
| Energia | 0.0027 ± 0.0012 | 0.0030 ± 0.0012 | -0.0001 ± 0.0006 | 5.0 |
| Wasserstein W1 | 0.1006 ± 0.0141 | 0.0987 ± 0.0132 | 0.0764 ± 0.0115 | 1.8 |

z = quantos desvios-padrão do ruído o modelo fica acima do ruído (0 seria indistinguível de dados reais).

Permutações (rejeições de H0 a 5% em 10 realizações): energia 3/10 (n=250), 5/10 (n=500), 9/10 (n=1000); Wasserstein 6/10 (n=250).

## Marginais (média das realizações)

| Linha | D_KS | χ²/ν |
|---|---|---|
| [NII] | 0.0216 | 2.16 |
| Hα | 0.0255 | 4.65 |
| [OIII] | 0.0449 | 12.50 |
| Hβ | 0.0173 | 3.86 |

## Curva de gerações (fig_curva_geracoes.png)

R² médio de validação dos 13 estimadores: 0.575 (25), 0.595 (50), **0.603 (100)**, 0.599 (200). Com 200 gerações o treino sobe, mas a validação não melhora (cai em 6 dos 9 estimadores de Cholesky). 100 gerações continua sendo a escolha. O estimador L_Hβ,[OIII] ficou fora da figura e das médias por não ter poder preditivo (R² de validação 0.13 / -0.19 / 0.01 / -0.55); isso está dito no rodapé da figura.

## Arquivos

- `PARAGRAFOS_ARTIGO.md` + `referencias_novas.bib`: para colar no artigo.
- `fig_bpt_kde_diff_mediana.png` (Fig. 3), `fig_modelo_vs_nulo.png` (Fig. 5), `fig_marginais_mediana.png`, `fig_bpt_cores_azmass_mediana.png`: realização mediana.
- `fig_curva_geracoes.png`: escolha do número de gerações (25/50/100/200).
- `operon/`: modelos treinados. `dados/`: configuração, dados brutos e logs.
