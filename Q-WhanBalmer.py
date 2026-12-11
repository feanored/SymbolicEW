"""
Diagrama WHAN e decremento de Balmer em EW (R2-Q4.3), validação vs amostras geradas.

WHAN (Cid Fernandes et al. 2011): x = log([NII]/Hα), y = log EW(Hα), classes
  SF: x < -0.4 e EW(Hα) > 3 Å;  sAGN: x >= -0.4 e EW(Hα) > 6 Å;  wAGN: x >= -0.4 e 3 < EW(Hα) <= 6 Å;
  retired: EW(Hα) <= 3 Å (exceto passivas);  passive: EW(Hα) < 0.5 Å e EW([NII]) < 0.5 Å.
Decremento de Balmer em EW: log[EW(Hα)/EW(Hβ)] = Y_Hα − Y_Hβ; KS 1D, média, desvio e percentis.
Mesmas 200 realizações (mesmos sorteios) do G-AnaliseEnxuta.py.

Uso: python Q-WhanBalmer.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Saídas: <pasta>/dados/whan_balmer/{whan_balmer.json, realizacoes_whan_balmer.csv}, <pasta>/fig_whan_balmer.png
"""
import os, sys, json, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from metricas_plots import PlotsMetricas

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
SAIDA = os.path.join(PASTA, "dados", "whan_balmer"); os.makedirs(SAIDA, exist_ok=True)
spec = importlib.util.spec_from_file_location("G", "G-AnaliseEnxuta.py")
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
cfg = dict(G.PADRAO); cfg.update(json.load(open(os.path.join(PASTA, "dados", "config.json"), encoding="utf-8")))
p = PlotsMetricas(); L = p.targets[:4]          # [NII], Hα, [OIII], Hβ
d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
_, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
X = test[p.features].to_numpy(np.float64); V = test[L].to_numpy(np.float64)
g = G.Gerador(PASTA, cfg, p, X)
CL = ["SF", "sAGN", "wAGN", "retired", "passive"]


def whan(Y):
    x, ha, nii = Y[:, 0] - Y[:, 1], 10 ** Y[:, 1], 10 ** Y[:, 0]
    passive = (ha < 0.5) & (nii < 0.5)
    retired = (ha <= 3) & ~passive
    sf = (x < -0.4) & (ha > 3)
    sagn = (x >= -0.4) & (ha > 6)
    wagn = (x >= -0.4) & (ha > 3) & (ha <= 6)
    return {c: float(m.mean() * 100) for c, m in zip(CL, [sf, sagn, wagn, retired, passive])}


bv = V[:, 1] - V[:, 3]
rows = []
for r in range(cfg["n_realizacoes"]):
    s = g.amostrar(cfg["seed_base"] + r)
    b = s[:, 1] - s[:, 3]
    rows.append(dict(realizacao=r, **{f"whan_{c}": v for c, v in whan(s).items()},
                     balmer_KS=float(ks_2samp(bv, b).statistic), balmer_media=float(b.mean()), balmer_dp=float(b.std()),
                     balmer_p05=float(np.percentile(b, 5)), balmer_p95=float(np.percentile(b, 95))))
Rr = pd.DataFrame(rows); Rr.to_csv(os.path.join(SAIDA, "realizacoes_whan_balmer.csv"), index=False)
res = {"validacao": {"whan": whan(V), "balmer_media": float(bv.mean()), "balmer_dp": float(bv.std()),
                     "balmer_p05": float(np.percentile(bv, 5)), "balmer_p95": float(np.percentile(bv, 95))},
       "geradas": {c: dict(media=float(Rr[c].mean()), dp=float(Rr[c].std(ddof=1))) for c in Rr.columns if c != "realizacao"}}
json.dump(res, open(os.path.join(SAIDA, "whan_balmer.json"), "w", encoding="utf-8"), indent=2)

# figura: realização mediana do G
rmed = json.load(open(os.path.join(PASTA, "dados", "resumo.json"), encoding="utf-8"))["realizacao_mediana"]
s = g.amostrar(cfg["seed_base"] + rmed)
vx, vy, sx, sy = V[:, 0] - V[:, 1], V[:, 1], s[:, 0] - s[:, 1], s[:, 1]
XL, YL = (-2, 1), (-0.8, 3)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axs[0]
ax.scatter(sx, sy, s=2, color="red", alpha=0.25, edgecolors="none", rasterized=True, label="Generated samples")
for (x, y), cor, ls, lw, lab in [((vx, vy), "blue", "--", 1.6, "validation set"), ((sx, sy), "black", "-", 1.2, "generated samples")]:
    Xg, Yg, Z, kde, nc = p.get_densities_norm(x, y, xlim=XL, ylim=YL)
    ax.contour(Xg, Yg, Z, colors=cor, linestyles=ls, linewidths=lw,
               levels=np.quantile(kde(np.vstack([x, y])) / nc, [0.1, 0.2, 0.4, 0.6]))
    ax.plot([], [], ls, color=cor, lw=lw, label=f"Density levels ({lab})")
ax.vlines(-0.4, np.log10(3), 3, color="darkblue", alpha=0.8, label="S06 SF/AGN")
ax.hlines(np.log10(6), -0.4, 1, color="green", alpha=0.8, label="sAGN/wAGN (6 Å)")
ax.hlines(np.log10(3), -2, 1, color="darkred", alpha=0.8, label="Retired (3 Å)")
ax.text(-1.6, 2.6, "SF"); ax.text(0.3, 1.3, "sAGN"); ax.text(0.3, 0.6, "wAGN"); ax.text(-1.6, 0.1, "Retired")
ax.set_xlim(*XL); ax.set_ylim(*YL); ax.grid(True, alpha=0.2)
ax.set_xlabel(r"$\log_{10}$([NII] / H$\alpha$)"); ax.set_ylabel(r"$\log_{10}$(EW H$\alpha$ / $\mathrm{\AA}$)")
ax.set_title("(a) WHAN diagram (median realization)")
ax.legend(loc="upper right", fontsize=7.5, markerscale=4)
ax = axs[1]
b = s[:, 1] - s[:, 3]
edges = np.linspace(min(bv.min(), b.min()), max(bv.max(), b.max()), 81)
ax.hist(b, bins=edges, density=True, color="red", alpha=0.45, label="Generated samples")
ax.hist(bv, bins=edges, density=True, histtype="step", color="darkblue", lw=2, label="Validation set")
ax.set_xlabel(r"$\log_{10}$[EW(H$\alpha$) / EW(H$\beta$)]"); ax.set_ylabel("Density")
g_ = res["geradas"]
ax.set_title("(b) Balmer decrement in EW\n" + r"$D_{\rm KS} = %.3f \pm %.3f$ (200 realizations)"
             % (g_["balmer_KS"]["media"], g_["balmer_KS"]["dp"]), fontsize=11)
ax.legend(fontsize=9, frameon=False); ax.grid(True, alpha=0.2)
fig.tight_layout(); fig.savefig(os.path.join(PASTA, "fig_whan_balmer.png"), dpi=200); plt.close(fig)
print(json.dumps(res, indent=1)); print("FIM")
