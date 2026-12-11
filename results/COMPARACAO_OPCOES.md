# Comparação das opções

| Item | Opção 1: modelos atuais | Opção 2: 100 gerações | Opção 3: Cholesky + 100 ger. |
|---|---|---|---|
| Σ que precisaram de correção | 59.1% | 73.0% | 0.0% |
| |ρ| > 1 em Hα–Hβ | 41.2% | 53.4% | 0.0% |
| KS-2D: modelo | 0.1288 ± 0.0118 | 0.1058 ± 0.0092 | 0.1110 ± 0.0102 |
| KS-2D: z vs ruído | 9.9 | 7.5 | 7.9 |
| D_KL: modelo | 0.5426 ± 0.0125 | 0.6182 ± 0.0163 | 0.5070 ± 0.0108 |
| D_KL: z vs ruído | 15.7 | 18.7 | 12.6 |
| Energia: modelo | 0.0033 ± 0.0012 | 0.0030 ± 0.0012 | 0.0027 ± 0.0012 |
| Energia: z vs ruído | 5.4 | 5.4 | 5.0 |
| Wasserstein W1: modelo | 0.1047 ± 0.0118 | 0.1041 ± 0.0127 | 0.1006 ± 0.0141 |
| Wasserstein W1: z vs ruído | 2.2 | 2.2 | 1.8 |
| Permutação energia: rejeições (n=250 / 500 / 1000) | 3 / 8 / 10 de 10 | 2 / 5 / 10 de 10 | 3 / 5 / 9 de 10 |
| Permutação Wasserstein: rejeições (n=250) | 7 de 10 | 5 de 10 | 6 de 10 |
| Marginais D_KS ([NII] / Hα / [OIII] / Hβ) | 0.023 / 0.023 / 0.044 / 0.028 | 0.018 / 0.023 / 0.042 / 0.019 | 0.022 / 0.025 / 0.045 / 0.017 |
| Marginais χ²/ν ([NII] / Hα / [OIII] / Hβ) | 2.8 / 4.7 / 11.6 / 6.4 | 2.1 / 3.8 / 12.2 / 3.0 | 2.2 / 4.6 / 12.5 / 3.9 |
| R² médio de validação dos estimadores (opção 3: alvos de Cholesky, não comparável) | 0.470 | 0.529 | 0.441 |

- z = quantos desvios-padrão do ruído o modelo fica acima dele (0 = indistinguível de dados reais). Menor é melhor em todas as linhas.
- Ruído (metade A vs metade B da validação, igual para as 3 opções): KS-2D 0.0399, D_KL 0.5347, Energia -0.0001, W1 0.0764.
- Detalhes de cada opção: results/<opção>/RESUMO.md; texto para o artigo: results/<opção>/PARAGRAFOS_ARTIGO.md.

## O que é a opção com Cholesky (opção 3)

É um jeito de garantir que a matriz de covariância Σ prevista pelo Operon seja sempre válida.

**O problema (opções 1 e 2).** Cada galáxia precisa de uma Σ 4×4, com as 4 variâncias e as 6 covariâncias das linhas.
Nas opções 1 e 2, cada um desses 10 números é previsto por uma equação separada, sem que nenhuma "saiba" das outras.
O conjunto resultante muitas vezes não forma uma matriz de covariância possível. Por exemplo, a correlação implícita
entre Hα e Hβ passa de 1 em 41% das galáxias, o que é matematicamente impossível. Sem correção não dá para sortear
amostras, então 59% das matrizes precisam ser "consertadas" à força antes da amostragem, zerando os autovalores
negativos. Os revisores criticaram exatamente isso (R1-10, R2-Q3.6).

**A solução (opção 3).** Toda matriz de covariância válida pode ser escrita como Σ = L Lᵀ, onde L é uma matriz
triangular inferior (zeros acima da diagonal) com a diagonal positiva. Essa é a decomposição de Cholesky. O caminho
também vale ao contrário: **qualquer** L desse tipo, multiplicada pela sua transposta, dá uma Σ válida.

Então, em vez de prever Σ, o Operon prevê os 10 elementos de L:

- os 4 da diagonal, na forma log L_ii, porque a exponencial garante que fiquem positivos;
- os 6 de baixo, L_ij, que podem ter qualquer valor.

Quaisquer que sejam os valores que as equações produzirem, Σ = L Lᵀ sai sempre válida. Com isso, nenhuma matriz
precisa de correção, nenhuma correlação passa de 1 e nada precisa ser consertado.

**Bônus.** A amostragem fica mais simples, porque amostra = μ + L·z, com z normal padrão.

**Custo.** Os 10 números de L são menos interpretáveis que "variância de Hα" ou "covariância Hα–Hβ". Para recuperar
esses valores é preciso multiplicar L Lᵀ. A técnica é padrão em estatística (Pinheiro & Bates 1996).

