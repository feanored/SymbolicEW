# Retreino dos 14 estimadores com orçamento corrigido + comparação justa (10 realizações) com os antigos
import time, json, os, numpy as np, pandas as pd, pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib; matplotlib.use("Agg")
from metricas_plots import *
p = PlotsMetricas(); L = p.targets[:4]
d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
train, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
lhc = pd.read_parquet("train_lhc_hoje.parquet")
tlhc = p.lhs_subsample_with_stats(test, p.features, L, n=1000, k_neighbors=100, seed=7)
X = lhc[p.features].values.astype(np.float64); Xt = tlhc[p.features].values.astype(np.float64)
items = ([(f"{l}_mean", f"{l}_all_mean", f"{l}_mean") for l in L] + [(f"{l}_std", f"{l}_all_std", f"{l}_std") for l in L]
         + [(f"cov_{a}_{b}", f"{a}_{b}_all_cov", f"cov_{a}_{b}") for a, b in p.cov_pairs])
cfg = {"random_state": 4321, "population_size": 2000, "generations": 100, "max_evaluations": 10**9,
       "allowed_symbols": "add,sub,mul,aq,constant,variable,pow,exp,tanh", "max_length": 25, "max_depth": 100,
       "optimizer_iterations": 1000, "model_selection_criterion": "bayesian_information_criterion",
       "objectives": ["r2", "length"], "n_threads": 12}
novos, antigos, tab = {}, {}, []
for key, fname, col in items:
    antigos[key] = pickle.load(open(f"results/antigo/operon/{fname}.pkl", "rb"))
    if os.path.exists(f"results/operon/{fname}.pkl"):
        m = p.load_operon(fname); dt = float("nan")
    else:
        t0 = time.perf_counter(); m = p.treinar_operon(cfg, X, lhc[col].values.astype(np.float64)); dt = time.perf_counter() - t0
        p.save_operon(m, fname)
    novos[key] = m
    for nome, mod in (("antigo", antigos[key]), ("novo", m)):
        s = mod.stats_
        tab.append(dict(estimador=key, modelo=nome, gens=s["generations"], r2_lhc_treino=s["model_r2"], bic=s["model_bic"],
                        complexidade=s["model_complexity"], r2_lhc_val=r2_score(tlhc[col], mod.predict(Xt)), segundos=dt if nome == "novo" else None))
    print(key, f"{dt:.0f}s", "R2val antigo=%.4f novo=%.4f" % (tab[-2]["r2_lhc_val"], tab[-1]["r2_lhc_val"]), flush=True)
    pd.DataFrame(tab).to_csv("tabela_estimadores.csv", index=False)
tx = test[T.nii.value] - test[T.ha.value]; ty = test[T.oiii.value] - test[T.hb.value]
res = []
for nome, mods in (("antigo", antigos), ("novo", novos)):
    for r in range(10):
        np.random.seed(1000 + r)
        pc = p.gerar_amostras(mods, f"cmp_{nome}", test, seed=1000 + r)
        a = pd.read_csv(f"results/amostras_all_cmp_{nome}_{1000 + r}.csv").dropna().reset_index(drop=True)
        ax = a[T.nii.value] - a[T.ha.value]; ay = a[T.oiii.value] - a[T.hb.value]
        ks = ks_test_2d(tx, ty, ax, ay, n_max=2000, n_perm=9, random_state=1000 + r, n_jobs=12)
        kd = p.plot_kde_diff_bpt(tx, ty, ax, ay, label1="v", label2="s", titulo="", ks=ks); plt.close("all")
        res.append(dict(modelo=nome, realizacao=r, p_correcao=pc, ks2d_D=ks["D"], d_kl=kd["kl"]))
        print(nome, r, f"corr={pc:.2f}% KS={ks['D']:.4f} KL={kd['kl']:.4f}", flush=True)
        pd.DataFrame(res).to_csv("comparacao_realizacoes.csv", index=False)
print("FIM")
