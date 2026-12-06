# opcao3_cholesky_100ger

> Layout atual (2026-12-05): na raiz da pasta ficam só RESUMO.md, PARAGRAFOS_ARTIGO.md, referencias_novas.bib, as 4 figuras e operon/. Todo o resto (config.json, CSVs, JSONs, logs, parquets, scripts) está nesta subpasta dados/. Para rodar de novo: `python G-AnaliseEnxuta.py results/<opção>` (lê dados/config.json).

Uma das três versões preparadas para a revisão do artigo (Astronomy & Computing), para comparação com o orientador.
Os modelos do artigo em `results/operon/` não são alterados por nenhuma das opções.

## O que tem aqui
- `operon/`: pickles dos estimadores desta opção (carregar com `pickle.load`).
- `config.json`: TODA a configuração da análise (nº de realizações, seeds, tamanhos de sub-amostra, permutações, bins, tipo de Σ).
  Para mudar algo: edite o config.json, apague o(s) arquivo(s) de resultado correspondentes e rode de novo
  `python G-AnaliseEnxuta.py results/opcao3_cholesky_100ger` (na raiz do SymbolicEW). O que já existe é reaproveitado.
- `realizacoes.csv`: uma linha por realização (seed própria), com E, W1, KS-2D, D_KL para (i) validação inteira vs amostras,
  (ii) nulo split-half e (iii) modelo no mesmo tamanho; marginais (KS 1D sem binagem e χ² de duas amostras).
- `permutacoes.csv`: p-valores por permutação (energia e Wasserstein) em poucas realizações, por tamanho de sub-amostra.
- `diagnostico_sigma.json`: % de Σ regularizadas, % de |ρ| implícito > 1, % de σ < 0.
- `amostras_realizacao_mediana.csv` + `fig_bpt_kde_diff_mediana.png`: realização MEDIANA (substitui a "melhor seed" da Fig. 3).
- `fig_modelo_vs_nulo.png`: histogramas modelo vs nulo split-half (substitui a Fig. 5).
- `fig_marginais_mediana.png`: densidades marginais das 4 EWs (validação vs amostras), com D_KS sem binagem e χ²/ν de duas amostras; bins cobrindo todo o intervalo.
- `fig_bpt_cores_azmass_mediana.png`: BPT das amostras coloridas por aZmass (como a figura do artigo).
- `resumo.json` / `RESUMO.md`: números consolidados (português).
- `PARAGRAFOS_ARTIGO.md`: parágrafos em LaTeX (inglês) prontos para colar no artigo, já com os números desta opção.
- `referencias_novas.bib`: BibTeX das referências novas citadas nos parágrafos (copiar para referencias.bib; conferir).
- `analise.log`: log da execução.

## Para apagar e refazer só uma etapa
- realizações: apague `realizacoes.csv`; permutações: apague `permutacoes.csv`; textos/figuras são sempre regenerados.

## Específico da opção 3
- Treino: `H-OperonCholesky.py` (raiz do SymbolicEW). Médias copiadas da opção 2 (mesma config e mesmo LHS → mesmos modelos).
- `alvos_cholesky_treino.parquet`: alvos log(L_ii) e L_ij calculados por célula (Σ_cell com ddof = 1).
- `tabela_estimadores_cholesky.csv`: R² treino/validação, BIC, complexidade e expressão de cada um dos 10 estimadores de Cholesky.
- `config_treino.json`: configuração do Operon usada.
