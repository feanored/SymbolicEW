"""
Tempo de inferência do gerador (R2-Q1.a, Q2.7, Q6.1): custo de produzir as 4 EWs para 10^6 galáxias.

Caminhos medidos (mesma máquina, mediana de N_REP repetições):
  eq_numpy      as 14 equações simplificadas (Tabelas 3 a 5 + constantes), avaliadas com NumPy
                (é o que um código de SAM faria: fórmulas fechadas, sem dependências)
  eq_operon     os mesmos 14 estimadores pelo predict() dos modelos pyoperon salvos
  sorteio       montar L(X) e sortear μ + L z (dado μ e os 10 elementos de L já avaliados)
  rf_1 / rf_12  Random Forest do benchmark do Apêndice B (4 regressores, 3 entradas), 1 e 12 threads;
                treinado uma vez e salvo em results/compare_sr/rf_tempo/ (compactado, fora do git)

Uso: python O-TempoInferencia.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Saídas: <pasta>/dados/tempo_inferencia/{tempo_inferencia.json, RESUMO.md}
"""
import os, sys, json, time, pickle, platform
import numpy as np
import pandas as pd
import sympy as sp
import joblib
from sklearn.model_selection import train_test_split
from metricas_plots import PlotsMetricas

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
SAIDA = os.path.join(PASTA, "dados", "tempo_inferencia"); os.makedirs(SAIDA, exist_ok=True)
N, N_REP = 1_000_000, 5
p = PlotsMetricas(); L = p.targets[:4]
d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
rng = np.random.default_rng(2026)
X = d[p.features].to_numpy(np.float64)[rng.integers(0, len(d), N)]      # 10^6 entradas reais, com reposição
cfg = json.load(open(os.path.join(PASTA, "dados", "config.json"), encoding="utf-8"))
mdir = os.path.join(PASTA, cfg.get("modelos", "operon"))
nomes = ([f"{l}_all_mean" for l in L] + [f"chol_log_{l}" for l in L]
         + [f"chol_{L[i]}_{L[j]}" for i in range(4) for j in range(i)])


def cronometra(f):
    ts = []
    for _ in range(N_REP):
        t0 = time.perf_counter(); out = f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.min(ts)), out


# 1) equações simplificadas -> funções NumPy
simp = json.load(open(os.path.join(PASTA, "dados", "simplificacao", "simplificacao.json"), encoding="utf-8"))
Xs = sp.symbols("X1:7")
fun = {n: sp.lambdify(Xs, sp.sympify(simp[n]["simplificada"]), "numpy") for n in nomes}
cols = [X[:, j] for j in range(6)]


def eq_numpy():
    return np.column_stack([np.broadcast_to(fun[n](*cols), (N,)) for n in nomes])


mods = {n: pickle.load(open(os.path.join(mdir, n + ".pkl"), "rb")) for n in nomes}


def eq_operon():
    return np.column_stack([mods[n].predict(X) for n in nomes])


t_np, t_np_min, E = cronometra(eq_numpy)
t_op, t_op_min, Eo = cronometra(eq_operon)
dif = float(np.nanmax(np.abs(E - Eo)))


def sorteio():
    Lm = np.zeros((N, 4, 4))
    for i in range(4):
        Lm[:, i, i] = np.exp(E[:, 4 + i])
    k = 8
    for i in range(4):
        for j in range(i):
            Lm[:, i, j] = E[:, k]; k += 1
    z = np.random.default_rng(1).standard_normal((N, 4))
    return E[:, :4] + np.einsum("nij,nj->ni", Lm, z)


t_s, t_s_min, _ = cronometra(sorteio)

# 2) Random Forest do benchmark (mesma configuração do A-CompareSR.py)
fr = ["aZmass", "atflux", "mass"]
rdir = "results/compare_sr/rf_tempo"; os.makedirs(rdir, exist_ok=True)
rpath = os.path.join(rdir, "rf_modelos.joblib")
if os.path.exists(rpath):
    rfs = joblib.load(rpath)
else:
    from sklearn.ensemble import RandomForestRegressor
    Xtr, _, ytr, _ = train_test_split(d[fr].values, d[L].values, test_size=0.3, random_state=4321)
    rfs = []
    for i in range(4):
        m = RandomForestRegressor(n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=2,
                                  random_state=4321, n_jobs=12).fit(Xtr, ytr[:, i])
        rfs.append(m)
    joblib.dump(rfs, rpath, compress=3)
    open(os.path.join(rdir, ".gitignore"), "w").write("*.joblib\n")
Xr = pd.DataFrame(X[:, [p.features.index(f) for f in fr]], columns=fr).values
res_rf = {}
for nj in (1, 12):
    for m in rfs:
        m.n_jobs = nj
    res_rf[nj] = cronometra(lambda: np.column_stack([m.predict(Xr) for m in rfs]))[:2]

cpu = platform.processor() or platform.machine()
res = {"N": N, "repeticoes": N_REP, "cpu": cpu, "python": platform.python_version(),
       "eq_numpy_s": t_np, "eq_numpy_min_s": t_np_min, "eq_operon_s": t_op, "eq_operon_min_s": t_op_min,
       "sorteio_s": t_s, "sorteio_min_s": t_s_min, "dif_max_numpy_operon": dif,
       "rf_1thread_s": res_rf[1][0], "rf_12threads_s": res_rf[12][0],
       "total_numpy_s": t_np + t_s, "total_operon_s": t_op + t_s,
       "us_por_galaxia_numpy": (t_np + t_s) / N * 1e6, "us_por_galaxia_operon": (t_op + t_s) / N * 1e6,
       "us_por_galaxia_rf_1": res_rf[1][0] / N * 1e6, "us_por_galaxia_rf_12": res_rf[12][0] / N * 1e6,
       "tamanho_rf_MB": os.path.getsize(rpath) / 1e6,
       "tamanho_pickles_operon_kB": sum(os.path.getsize(os.path.join(mdir, n + ".pkl")) for n in nomes) / 1e3}
json.dump(res, open(os.path.join(SAIDA, "tempo_inferencia.json"), "w", encoding="utf-8"), indent=2)
md = f"""# Tempo de inferência ({N:,} galáxias, mediana de {N_REP} repetições)

| Caminho | Tempo (s) | µs por galáxia |
|---|---|---|
| 14 equações, NumPy | {t_np:.2f} | {t_np/N*1e6:.2f} |
| 14 estimadores, pyoperon predict | {t_op:.2f} | {t_op/N*1e6:.2f} |
| Montar L e sortear μ + L z | {t_s:.2f} | {t_s/N*1e6:.2f} |
| **Total (NumPy + sorteio)** | **{t_np+t_s:.2f}** | **{(t_np+t_s)/N*1e6:.2f}** |
| Random Forest (4 regressores), 1 thread | {res_rf[1][0]:.2f} | {res_rf[1][0]/N*1e6:.2f} |
| Random Forest, 12 threads | {res_rf[12][0]:.2f} | {res_rf[12][0]/N*1e6:.2f} |

Diferença máxima NumPy vs pyoperon: {dif:.1e}. Tamanho: RF {res['tamanho_rf_MB']:.0f} MB (compactado);
14 pickles do Operon {res['tamanho_pickles_operon_kB']:.0f} kB. CPU: {cpu}.
O RF é determinístico (só a média); o gerador inclui o sorteio.
"""
open(os.path.join(SAIDA, "RESUMO.md"), "w", encoding="utf-8").write(md)
print(md, "\nFIM")
