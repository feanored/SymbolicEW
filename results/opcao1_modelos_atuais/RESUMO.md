# Opção 1 (modelos atuais do artigo)

14 estimadores originais (results/operon), 6–12 gerações efetivas (max_evaluations padrão 1e6). Σ montada a partir de 4 σ + 6 cov e regularizada por autovalores.

Matrizes Σ que precisaram de correção: **59.1%**; correlação implícita |ρ| > 1 em Hα–Hβ: **41.2%**.

## Plano BPT (200 realizações, média ± DP)

| Métrica | Modelo, amostra inteira | Modelo, metade | Ruído (metade A vs B) | z |
|---|---|---|---|---|
| KS-2D | 0.1288 ± 0.0118 | 0.1283 ± 0.0116 | 0.0399 ± 0.0089 | 9.9 |
| D_KL | 0.5426 ± 0.0125 | 0.8345 ± 0.0281 | 0.5347 ± 0.0192 | 15.7 |
| Energia | 0.0033 ± 0.0012 | 0.0032 ± 0.0011 | -0.0001 ± 0.0006 | 5.4 |
| Wasserstein W1 | 0.1047 ± 0.0118 | 0.1024 ± 0.0120 | 0.0764 ± 0.0115 | 2.2 |

z = quantos desvios-padrão do ruído o modelo fica acima do ruído (0 seria indistinguível de dados reais).

Permutações (rejeições de H0 a 5% em 10 realizações): energia 3/10 (n=250), 8/10 (n=500), 10/10 (n=1000); Wasserstein 7/10 (n=250).

## Marginais (média das realizações)

| Linha | D_KS | χ²/ν |
|---|---|---|
| [NII] | 0.0235 | 2.77 |
| Hα | 0.0229 | 4.70 |
| [OIII] | 0.0439 | 11.59 |
| Hβ | 0.0279 | 6.41 |

## Arquivos

- `PARAGRAFOS_ARTIGO.md` + `referencias_novas.bib`: para colar no artigo.
- `fig_bpt_kde_diff_mediana.png` (Fig. 3), `fig_modelo_vs_nulo.png` (Fig. 5), `fig_marginais_mediana.png`, `fig_bpt_cores_azmass_mediana.png`: realização mediana.
- `operon/`: modelos treinados. `dados/`: configuração, dados brutos e logs.
