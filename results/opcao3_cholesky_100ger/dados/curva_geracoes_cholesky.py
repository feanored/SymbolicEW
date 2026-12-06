"""
Curva de gerações para a opção 3 (Cholesky): treina os 10 estimadores de L (log L_ii e L_ij)
com 25, 50 e 200 gerações. O ponto de 100 gerações já existe (modelos de ../operon) e as 4 médias
são idênticas às da opção 2 (curva já em results/opcao2_100ger/dados).
Mesma configuração da curva da opção 2 (curva_geracoes_14.py): n_threads = 4, 3 treinos em paralelo.

Salva cada modelo em curva_modelos/<alvo>_g<ger>.pkl e cada linha em curva_geracoes_cholesky.csv;
o que já existe é pulado. Uso (na raiz do SymbolicEW):
    python results/opcao3_cholesky_100ger/dados/curva_geracoes_cholesky.py
"""
import os, sys, time, pickle, importlib.util
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.getcwd()
GENS = [25, 50, 200]
N_JOBS, N_THREADS = 3, 4
FATOR = {25: 0.27, 50: 0.55, 100: 1.0, 200: 2.3}   # tempo relativo a 100 gerações (do piloto)
BASE = {"random_state": 4321, "population_size": 2000,
        "allowed_symbols": "add,sub,mul,aq,constant,variable,pow,exp,tanh",
        "max_length": 25, "max_depth": 100, "optimizer_iterations": 1000,
        "model_selection_criterion": "bayesian_information_criterion",
        "objectives": ["r2", "length"], "n_threads": N_THREADS, "max_evaluations": 10**10}
CSV = os.path.join(AQUI, "curva_geracoes_cholesky.csv")
MDIR = os.path.join(AQUI, "curva_modelos")


def treina(alvo, g, X, y, Xt, yt):
    sys.path.insert(0, RAIZ)
    from sklearn.metrics import r2_score
    from metricas_plots import PlotsMetricas
    p = PlotsMetricas()
    t0 = time.perf_counter(); m = p.treinar_operon({**BASE, "generations": g}, X, y); dt = time.perf_counter() - t0
    pickle.dump(m, open(os.path.join(MDIR, f"{alvo}_g{g}.pkl"), "wb"))
    s = m.stats_
    return dict(alvo=alvo, gens=g, gens_efetivas=s["generations"], segundos=round(dt, 1), r2_treino=s["model_r2"],
                r2_val=r2_score(yt, m.predict(Xt)), bic=s["model_bic"], complexidade=s["model_complexity"],
                expr=m.expression, n_threads=N_THREADS)


if __name__ == "__main__":
    sys.path.insert(0, RAIZ)
    from sklearn.model_selection import train_test_split
    from metricas_plots import PlotsMetricas
    spec = importlib.util.spec_from_file_location("hchol", os.path.join(RAIZ, "H-OperonCholesky.py"))
    hchol = importlib.util.module_from_spec(spec); spec.loader.exec_module(hchol)
    os.makedirs(MDIR, exist_ok=True)
    p = PlotsMetricas(); L = p.targets[:4]
    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    _, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
    lhc = pd.read_parquet(os.path.join(AQUI, "train_lhc_hoje.parquet"))
    tlhc = p.lhs_subsample_with_stats(test, p.features, L, n=1000, k_neighbors=100, seed=7)
    Y, _ = hchol.alvos_cholesky(lhc, L); Yt, _ = hchol.alvos_cholesky(tlhc, L)
    X = lhc[p.features].values.astype(np.float64); Xt = tlhc[p.features].values.astype(np.float64)

    tab = pd.read_csv(os.path.join(AQUI, "tabela_estimadores_cholesky.csv")).set_index("estimador")
    feitas = pd.read_csv(CSV) if os.path.exists(CSV) else pd.DataFrame(columns=["alvo", "gens"])
    ja = set(zip(feitas.alvo, feitas.gens))
    tarefas = [(a, g) for a in Y.columns for g in GENS if (a, g) not in ja]
    peso = {t: tab.loc[t[0], "segundos"] * FATOR[t[1]] for t in tarefas}
    tarefas.sort(key=lambda t: -peso[t])            # mais longas primeiro (melhor balanceamento)
    W = sum(peso.values()); wfeito = 0.0
    print(f"tarefas: {len(tarefas)} | estimativa sequencial {W/60:.0f} min | {N_JOBS} em paralelo x {N_THREADS} threads", flush=True)

    t0 = time.time(); rows = feitas.to_dict("records")
    gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(treina)(a, g, X, Y[a].values.astype(np.float64), Xt, Yt[a].values.astype(np.float64)) for a, g in tarefas)
    for k, r in enumerate(gen, 1):
        rows.append(r); pd.DataFrame(rows).to_csv(CSV, index=False)
        wfeito += peso[(r["alvo"], r["gens"])]; el = time.time() - t0
        eta = el * (W - wfeito) / wfeito
        print(f"[{k}/{len(tarefas)}] {r['alvo']} g={r['gens']} {r['segundos']/60:.1f} min r2_val={r['r2_val']:.3f} "
              f"| decorrido {el/60:.0f} min | faltam ~{eta/60:.0f} min", flush=True)
    print("CURVA_CHOL_OK", flush=True)
