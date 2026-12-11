# Sensibilidade à semente evolutiva do Operon (R2-Q3.10)

Mesmo LHS de treino, mesma configuração e mesma validação da versão final; só muda o `random_state` do Operon.
Sementes: 4321 (artigo, modelos em `../operon`), 1637, 3576, 7910, 8334 (modelos em `s<semente>/operon`).
Métricas BPT: 50 realizações por semente, com os mesmos sorteios para todas.

- R² de validação médio: médias 0,850 a 0,859; Cholesky 0,437 a 0,452. Complexidade total 664 a 688 nós.
- A_V nas médias: [NII] e Hα em 5/5 sementes, [OIII] em 3/5, Hβ em 1/5.
- D_KS 0,116 ± 0,020 entre sementes (Monte Carlo 0,010); D_KL 0,545 ± 0,037 (Monte Carlo 0,012).
- A semente 4321 dá o D_KS mediano e o menor D_KL. Composta superpovoada em todas (19,6% a 21,1%, validação 16,0%).

Tabela 9 do artigo. Detalhes em `dados/` (resumo_por_semente.csv, estimadores_sementes.csv, presenca_variaveis_sementes.csv).
Refazer: `python M-SementesOperon.py` (treino, pula o que existe) e `python M-SementesOperon.py --analise`.
