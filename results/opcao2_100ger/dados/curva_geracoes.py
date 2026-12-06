# Curva de validação: R² fora da amostra vs nº de gerações (max_evaluations alto para não truncar)
import time, sys, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from metricas_plots import PlotsMetricas
p = PlotsMetricas(); L = p.targets[:4]
d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
train, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
lhc = pd.read_parquet("train_lhc_hoje.parquet")
tlhc = p.lhs_subsample_with_stats(test, p.features, L, n=1000, k_neighbors=100, seed=7)
X = lhc[p.features].values.astype(np.float64); Xt = tlhc[p.features].values.astype(np.float64)
base = {"random_state": 4321, "population_size": 2000,
        "allowed_symbols": "add,sub,mul,aq,constant,variable,pow,exp,tanh",
        "max_length": 25, "max_depth": 100, "optimizer_iterations": 1000,
        "model_selection_criterion": "bayesian_information_criterion",
        "objectives": ["r2", "length"], "n_threads": 12, "max_evaluations": 10**10}
alvos = ["oiii_5007_ew_mean", "halpha_ew_std", "cov_halpha_ew_hbeta_ew", "cov_nii_6584_ew_oiii_5007_ew"]
GENS = [25, 50, 100, 200, 400]
rows = []
for alvo in alvos:
    y = lhc[alvo].values.astype(np.float64); yt = tlhc[alvo].values.astype(np.float64)
    for g in GENS:
        t0 = time.perf_counter(); m = p.treinar_operon({**base, "generations": g}, X, y); dt = time.perf_counter() - t0
        s = m.stats_
        rows.append(dict(alvo=alvo, gens=g, gens_efetivas=s["generations"], segundos=round(dt, 1),
                         r2_treino=s["model_r2"], r2_val=r2_score(yt, m.predict(Xt)), bic=s["model_bic"],
                         complexidade=s["model_complexity"], expr=m.expression))
        print(alvo, g, s["generations"], f"{dt:.0f}s", f"r2_tr={s['model_r2']:.4f}", f"r2_val={rows[-1]['r2_val']:.4f}", f"cx={s['model_complexity']}", flush=True)
        pd.DataFrame(rows).to_csv("curva_geracoes.csv", index=False)
