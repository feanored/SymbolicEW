# Simplificação SymPy das 14 equações (opção 3)

- Nós (contagem SymPy, binária): 1050 antes, 854 depois.
- Constantes: 200 antes, 189 depois.
- Complexidade Operon somada (artigo): 668.
- Constantes distintas nas tabelas (C_k; repetidas com sinal trocado viram -C_k): 188.
- Maior diferença simplificada vs original (float64, validação, relativa ao DP da saída): 2.3e-13.
- Maior diferença original float64 vs predict do Operon (float32): 3.0e-05 (arredondamento float32, amplificado por pow com expoentes grandes).
- Equações com constantes |C| > 100: 1; tanh saturadas em > 99% da validação: 0.

| equação | nós antes | nós depois | const. antes | const. depois | método | dif. máx./DP |
|---|---|---|---|---|---|---|
| mu [NII] | 72 | 54 | 14 | 14 | factor_terms | 1.9e-15 |
| mu Halpha | 87 | 71 | 15 | 15 | simplify | 0.0e+00 |
| mu [OIII] | 65 | 53 | 14 | 13 | factor_terms | 2.1e-15 |
| mu Hbeta | 72 | 58 | 14 | 15 | auto | 3.1e-15 |
| log L [NII] | 73 | 57 | 14 | 12 | simplify | 0.0e+00 |
| log L Halpha | 82 | 62 | 14 | 13 | auto | 0.0e+00 |
| log L [OIII] | 72 | 60 | 14 | 14 | factor_terms | 1.4e-14 |
| log L Hbeta | 77 | 63 | 15 | 15 | auto | 0.0e+00 |
| L Halpha,[NII] | 73 | 63 | 15 | 14 | factor_terms | 1.3e-14 |
| L [OIII],[NII] | 75 | 59 | 14 | 12 | factor_terms | 1.7e-15 |
| L [OIII],Halpha | 75 | 61 | 14 | 12 | factor_terms | 1.5e-15 |
| L Hbeta,[NII] | 77 | 67 | 15 | 14 | factor_terms | 8.7e-15 |
| L Hbeta,Halpha | 73 | 65 | 15 | 14 | factor_terms | 1.2e-15 |
| L Hbeta,[OIII] | 77 | 61 | 13 | 12 | factor_terms | 2.3e-13 |

Tabelas do artigo: tabelas_artigo.tex. Algarismos significativos das constantes por equação (menor número com diferença < 0.0001 DP): {'mu [NII]': 7, 'mu Halpha': 7, 'mu [OIII]': 6, 'mu Hbeta': 6, 'log L [NII]': 6, 'log L Halpha': 7, 'log L [OIII]': 7, 'log L Hbeta': 7, 'L Halpha,[NII]': 6, 'L [OIII],[NII]': 6, 'L [OIII],Halpha': 7, 'L Hbeta,[NII]': 8, 'L Hbeta,Halpha': 6, 'L Hbeta,[OIII]': 7}
