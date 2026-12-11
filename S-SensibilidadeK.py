"""
Versão barata da R2-Q3.4 (sem retreinar): ruído e sensibilidade dos momentos locais do LHS.

Reconstrói as 2000 células do LHS de treino (plano LatinHypercube com seed 42, o mesmo que gerou
train_lhc_hoje.parquet; conferido) e, para cada célula:
  1) ruído dos alvos com k = 100: erro-padrão bootstrap (B reamostragens) das 4 médias e dos 10
     elementos do fator de Cholesky; fração de ruído f = <SE²> / Var_células(alvo) e o teto de R²
     correspondente, 1 − f, a comparar com o R² obtido pelos estimadores;
  2) sensibilidade a k: alvos recalculados com k = 50 e 200 e R² dos estimadores JÁ TREINADOS (k = 100)
     contra esses alvos;
  3) momentos nos resíduos: covariância de Y − μ̂(X) na célula (μ̂ = equações das médias), razão entre
     as variâncias dos resíduos e as brutas (alargamento pela lei da covariância total), e R² dos
     estimadores de Cholesky contra os alvos calculados nos resíduos;
  4) sobreposição das células: em quantas células cada galáxia de treino aparece.

Uso: python S-SensibilidadeK.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Saídas: <pasta>/dados/sensibilidade_k/{sensibilidade_k.json, tabela_sensibilidade_k.csv}
"""
import os, sys, json, time, pickle
import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube
from sklearn.model_selection import train_test_split
from metricas_plots import PlotsMetricas

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
SAIDA = os.path.join(PASTA, "dados", "sensibilidade_k"); os.makedirs(SAIDA, exist_ok=True)
KS, B = [50, 100, 200], 200
p = PlotsMetricas(); L = p.targets[:4]
d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
train, _ = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
X = train[p.features].to_numpy(np.float64); Y = train[L].to_numpy(np.float64)
lhc = pd.read_parquet(os.path.join(PASTA, "dados", "train_lhc_hoje.parquet"))
cfg = json.load(open(os.path.join(PASTA, "dados", "config.json"), encoding="utf-8"))
mdir = os.path.join(PASTA, cfg.get("modelos", "operon"))
nomes = ([f"{l}_all_mean" for l in L] + [f"chol_log_{l}" for l in L]
         + [f"chol_{L[i]}_{L[j]}" for i in range(4) for j in range(i)])

# 1) células: mesma rotina de PlotsMetricas._lhs_cells, guardando os 200 vizinhos mais próximos em ordem
t0 = time.time()
ranks = np.array([(np.argsort(np.argsort(X[:, j])) + 0.5) / len(X) for j in range(6)]).T
plan = LatinHypercube(d=6, seed=42, optimization="random-cd").random(n=len(lhc))
avail = np.arange(len(X)); viz = np.zeros((len(plan), max(KS)), dtype=np.int64); rep = np.zeros(len(plan), dtype=np.int64)
for c, pt in enumerate(plan):
    dist = np.linalg.norm(ranks[avail] - pt, axis=1)
    bl = np.argmin(dist); rep[c] = avail[bl]
    idx = np.argpartition(dist, max(KS))[:max(KS)]
    viz[c] = avail[idx[np.argsort(dist[idx])]]
    avail = np.delete(avail, bl)
    if (c + 1) % 500 == 0:
        el = time.time() - t0
        print(f"células: {c+1}/{len(plan)} | decorrido {el/60:.1f} min | faltam ~{el/(c+1)*(len(plan)-c-1)/60:.1f} min", flush=True)
assert np.allclose(X[rep], lhc[p.features].to_numpy()), "plano LHS não reproduz o treino"


def alvos(Yc):
    """Yc: (n_cel, k, 4) -> (n_cel, 14) na ordem de `nomes` (médias, log L_ii, L_ij), cov com ddof = 1."""
    m = Yc.mean(1); r = Yc - m[:, None]
    S = np.einsum("cki,ckj->cij", r, r) / (Yc.shape[1] - 1)
    S = S + 1e-12 * np.eye(4)
    Lc = np.linalg.cholesky(S)
    out = [m[:, i] for i in range(4)] + [np.log(Lc[:, i, i]) for i in range(4)]
    out += [Lc[:, i, j] for i in range(4) for j in range(i)]
    return np.column_stack(out), S


T = {k: alvos(Y[viz[:, :k]]) for k in KS}
ref = pd.read_parquet(os.path.join(PASTA, "dados", "alvos_cholesky_treino.parquet"))
dif_ref = float(np.abs(T[100][0][:, 4:] - ref[nomes[4:]].to_numpy()).max())
dif_med = float(np.abs(T[100][0][:, :4] - lhc[[f"{l}_mean" for l in L]].to_numpy()).max())
print("conferência com os alvos do treino: máx |dif| Cholesky", dif_ref, "médias", dif_med, flush=True)

# 2) bootstrap com k = 100
rng = np.random.default_rng(2026)
soma, soma2 = np.zeros((len(plan), 14)), np.zeros((len(plan), 14))
for b in range(B):
    ii = rng.integers(0, 100, size=(len(plan), 100))
    tb = alvos(Y[np.take_along_axis(viz[:, :100], ii, axis=1)])[0]
    soma += tb; soma2 += tb ** 2
se2 = soma2 / B - (soma / B) ** 2

# 3) resíduos em relação às equações das médias
mu = np.column_stack([pickle.load(open(os.path.join(mdir, f"{l}_all_mean.pkl"), "rb")).predict(X) for l in L])
Tres, Sres = alvos((Y - mu)[viz[:, :100]])
pred = np.column_stack([pickle.load(open(os.path.join(mdir, n + ".pkl"), "rb")).predict(X[rep]) for n in nomes])


def r2(y, f):
    ok = np.isfinite(y) & np.isfinite(f)
    return float(1 - np.sum((y[ok] - f[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2))


linhas = []
for j, n in enumerate(nomes):
    y100 = T[100][0][:, j]
    f = float(np.mean(se2[:, j]) / np.var(y100, ddof=1))
    row = dict(estimador=n, fracao_ruido_k100=f, teto_R2=1 - f,
               R2_k50=r2(T[50][0][:, j], pred[:, j]), R2_k100=r2(y100, pred[:, j]), R2_k200=r2(T[200][0][:, j], pred[:, j]),
               corr_k50_k100=float(np.corrcoef(T[50][0][:, j], y100)[0, 1]),
               corr_k200_k100=float(np.corrcoef(T[200][0][:, j], y100)[0, 1]))
    if j >= 4:
        row["R2_residuos"] = r2(Tres[:, j], pred[:, j])
    linhas.append(row)
tab = pd.DataFrame(linhas).set_index("estimador")
tab.to_csv(os.path.join(SAIDA, "tabela_sensibilidade_k.csv"))

S100 = T[100][1]
razao_var = {l: float(np.median(Sres[:, i, i] / S100[:, i, i])) for i, l in enumerate(L)}
cont = np.bincount(viz[:, :100].ravel(), minlength=len(X))
res = {"n_celulas": len(plan), "k": KS, "bootstrap_B": B, "seed_lhs": 42,
       "conferencia_max_dif_cholesky": dif_ref, "conferencia_max_dif_medias": dif_med,
       "razao_mediana_var_residuos_sobre_bruta": razao_var,
       "sobreposicao": {"galaxias_em_ao_menos_uma_celula_pct": float(np.mean(cont > 0) * 100),
                        "celulas_por_galaxia_usada_media": float(cont[cont > 0].mean()),
                        "celulas_por_galaxia_usada_max": int(cont.max())},
       "tabela": tab.round(4).to_dict(orient="index")}
json.dump(res, open(os.path.join(SAIDA, "sensibilidade_k.json"), "w", encoding="utf-8"), indent=2)
pd.set_option("display.width", 220)
print(tab.round(3).to_string()); print(json.dumps({k: v for k, v in res.items() if k != "tabela"}, indent=1)); print("FIM")
