"""
Opção 3: estimadores Operon para a decomposição de Cholesky de Σ(X).

Em cada célula LHS calcula-se Σ_cell (ddof = 1 em toda a matriz) e seu fator de
Cholesky L (triangular inferior, Σ = L Lᵀ). O Operon aprende:
  - log(L_ii)  para i = 0..3  (garante L_ii > 0)
  - L_ij       para i > j     (6 termos, sem restrição)
Qualquer saída dos estimadores reconstrói uma Σ(X) = L Lᵀ positiva definida,
eliminando a regularização por autovalores (Pinheiro & Bates 1996).

As 4 médias são as mesmas da opção 2 (mesma configuração, mesmo LHS, Operon
determinístico) e são copiadas de results/opcao2_100ger/operon/.

Uso:  python H-OperonCholesky.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Cada estimador é salvo assim que termina; os já existentes são pulados.
"""
import os, sys, json, time, pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from metricas_plots import PlotsMetricas

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
OPERON_CFG = {
    "random_state": 4321, "population_size": 2000, "generations": 100, "max_evaluations": 10**9,
    "allowed_symbols": "add,sub,mul,aq,constant,variable,pow,exp,tanh", "max_length": 25,
    "max_depth": 100, "optimizer_iterations": 1000,
    "model_selection_criterion": "bayesian_information_criterion",
    "objectives": ["r2", "length"], "n_threads": 12,
}


def sigma_celulas(df, L):
    """Reconstrói Σ_cell (n_cel, 4, 4) com ddof = 1 a partir das colunas do LHS."""
    n = len(df)
    k = df["cell_size"].values.astype(float)
    S = np.zeros((n, 4, 4))
    for i, li in enumerate(L):
        # std das células foi calculado com ddof = 0 -> converte para ddof = 1
        S[:, i, i] = df[f"{li}_std"].values ** 2 * k / (k - 1)
    for i in range(4):
        for j in range(i):
            a, b = L[j], L[i]
            col = f"cov_{a}_{b}" if f"cov_{a}_{b}" in df else f"cov_{b}_{a}"
            S[:, i, j] = S[:, j, i] = df[col].values
    return S


def alvos_cholesky(df, L):
    S = sigma_celulas(df, L)
    out, jitter_usado = {}, 0
    Lc = np.zeros_like(S)
    for c in range(len(S)):
        eps = 0.0
        while True:
            try:
                Lc[c] = np.linalg.cholesky(S[c] + eps * np.eye(4)); break
            except np.linalg.LinAlgError:
                eps = 1e-10 if eps == 0 else eps * 10; jitter_usado += 1
    for i, li in enumerate(L):
        out[f"chol_log_{li}"] = np.log(Lc[:, i, i])
    for i in range(4):
        for j in range(i):
            out[f"chol_{L[i]}_{L[j]}"] = Lc[:, i, j]
    return pd.DataFrame(out, index=df.index), jitter_usado


if __name__ == "__main__":
    p = PlotsMetricas(); L = p.targets[:4]
    os.makedirs(f"{PASTA}/operon", exist_ok=True)
    lhc = pd.read_parquet(f"{PASTA}/dados/train_lhc_hoje.parquet")
    Y, jit = alvos_cholesky(lhc, L)
    Y.to_parquet(f"{PASTA}/dados/alvos_cholesky_treino.parquet")
    print(f"Alvos de Cholesky: {Y.shape[1]} colunas, células com jitter: {jit}", flush=True)

    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    _, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
    tlhc = p.lhs_subsample_with_stats(test, p.features, L, n=1000, k_neighbors=100, seed=7)
    Yt, _ = alvos_cholesky(tlhc, L)
    X = lhc[p.features].values.astype(np.float64)
    Xt = tlhc[p.features].values.astype(np.float64)

    tab_path = f"{PASTA}/dados/tabela_estimadores_cholesky.csv"
    tab = pd.read_csv(tab_path).to_dict("records") if os.path.exists(tab_path) else []
    feitos = {r["estimador"] for r in tab}
    tempos = []
    for alvo in Y.columns:
        arq = f"{PASTA}/operon/{alvo}.pkl"
        if os.path.exists(arq) and alvo in feitos:
            print(f"já existe: {alvo}", flush=True); continue
        t0 = time.perf_counter()
        m = p.treinar_operon(OPERON_CFG, X, Y[alvo].values.astype(np.float64))
        dt = time.perf_counter() - t0
        pickle.dump(m, open(arq, "wb"))
        s = m.stats_
        tab.append(dict(estimador=alvo, gens=s["generations"], r2_lhc_treino=s["model_r2"], bic=s["model_bic"],
                        complexidade=s["model_complexity"], r2_lhc_val=r2_score(Yt[alvo], m.predict(Xt)),
                        segundos=round(dt, 1), expressao=m.expression))
        pd.DataFrame(tab).to_csv(tab_path, index=False)
        tempos.append(dt); rest = sum(1 for a in Y.columns if not os.path.exists(f"{PASTA}/operon/{a}.pkl"))
        print(f"{alvo}: {dt:.0f}s gens={s['generations']} R2_treino={s['model_r2']:.4f} "
              f"R2_val={tab[-1]['r2_lhc_val']:.4f} | faltam {rest} estimadores, ~{np.mean(tempos)*rest/60:.0f} min", flush=True)
    json.dump({"operon": OPERON_CFG, "medias": "copiadas de results/opcao2_100ger/operon",
               "parametrizacao": "log(L_ii) e L_ij (i>j), Σ = L Lᵀ, momentos com ddof=1"},
              open(f"{PASTA}/dados/config_treino.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("FIM")
