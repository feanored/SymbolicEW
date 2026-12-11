"""
Nova Fig. 3 do artigo (R2-Q4.6): painel da validação ao lado do painel das amostras geradas, mesma
escala de cor (log Z_mass), e mapa de diferença das KDEs com contornos de alto contraste.
Usa a realização mediana já salva pelo G-AnaliseEnxuta.py (nada é re-sorteado).

Uso: python R-FiguraBPT.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Saída: <pasta>/fig_bpt_validacao_geradas.png
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from metricas_plots import PlotsMetricas

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
p = PlotsMetricas(); L = p.targets[:4]
d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
_, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
am = pd.read_csv(os.path.join(PASTA, "dados", "amostras_realizacao_mediana.csv"))
assert np.allclose(am["aZmass"].to_numpy(), test["aZmass"].to_numpy())   # mesma ordem de galáxias
rmed = json.load(open(os.path.join(PASTA, "dados", "resumo.json"), encoding="utf-8"))["realizacao_mediana"]
R = pd.read_csv(os.path.join(PASTA, "dados", "realizacoes.csv"))
kl, ks = R.loc[R.realizacao == rmed, ["completo_KL", "completo_KS2D"]].iloc[0]

vx, vy = (test[L[0]] - test[L[1]]).to_numpy(), (test[L[2]] - test[L[3]]).to_numpy()
sx, sy = (am[L[0]] - am[L[1]]).to_numpy(), (am[L[2]] - am[L[3]]).to_numpy()
z = test["aZmass"].to_numpy()
XLIM, YLIM = (-2, 1), (-1.5, 1.4)

Xg, Yg, Zv, kv, nv = p.get_densities_norm(vx, vy, xlim=XLIM, ylim=YLIM)
_, _, Zs, ks_, ns = p.get_densities_norm(sx, sy, xlim=XLIM, ylim=YLIM)
lv = np.quantile(kv(np.vstack([vx, vy])) / nv, [0.1, 0.2, 0.4, 0.6])
ls = np.quantile(ks_(np.vstack([sx, sy])) / ns, [0.1, 0.2, 0.4, 0.6])

plt.rcParams.update({"font.size": 13})
fig = plt.figure(figsize=(20, 6.2))
gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 0.045, 0.30, 1, 0.045], wspace=0.05)
a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharey=a0); a2 = fig.add_subplot(gs[4], sharey=a0)
cax1, cax2 = fig.add_subplot(gs[2]), fig.add_subplot(gs[5])
axs = [a0, a1, a2]
vmin, vmax = np.quantile(z, [0.01, 0.99])


def linhas(ax):
    x1 = np.arange(-2, 0.3, 0.01); x2 = np.arange(-2, 0, 0.01)
    ax.plot(x1, 0.61 / (x1 - 0.47) + 1.19, "--", color="dimgray", lw=1.4, label="Ke01")
    ax.plot(x2, 0.61 / (x2 - 0.05) + 1.3, "-", color="green", lw=1.4, label="Ka03")
    ax.text(-1.5, -0.5, "SF"); ax.text(-0.1, -1.0, "Comp."); ax.text(0.6, 0.6, "AGN")
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.grid(True, alpha=0.2)
    ax.set_xlabel(r"$\log_{10}$([NII] / H$\alpha$)")


cv = dict(colors="black", linestyles="--", linewidths=1.8, levels=lv)
csm = dict(colors="black", linestyles="-", linewidths=1.3, levels=ls)
for ax, (x, y), tit in [(axs[0], (vx, vy), "(a) Validation set"), (axs[1], (sx, sy), "(b) Generated samples")]:
    sc = ax.scatter(x, y, c=z, s=3, cmap="viridis", vmin=vmin, vmax=vmax, alpha=0.6, edgecolors="none", rasterized=True)
    ax.contour(Xg, Yg, Zv, **cv)
    if ax is axs[1]:
        ax.contour(Xg, Yg, Zs, **csm)
    linhas(ax); ax.set_title(tit)
cb = fig.colorbar(sc, cax=cax1)
cb.set_label(r"$\log Z_{\mathrm{mass}}$")

diff = Zs - Zv
m = np.abs(diff).max()
im = axs[2].pcolormesh(Xg, Yg, diff, cmap="RdBu_r", vmin=-m, vmax=m, shading="auto", rasterized=True)
axs[2].contour(Xg, Yg, Zv, **cv)
axs[2].contour(Xg, Yg, Zs, **csm)
linhas(axs[2])
axs[2].set_title("(c) Density difference: generated $-$ validation\n"
                 r"$D_{\rm KL} = %.2f$, $D_{\rm KS} = %.3f$" % (kl, ks), fontsize=12)
cb2 = fig.colorbar(im, cax=cax2)
cb2.set_label("density difference")
for ax in axs[1:]:
    ax.tick_params(labelleft=False)
axs[1].set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
axs[0].set_ylabel(r"$\log_{10}$([OIII] / H$\beta$)")
axs[0].plot([], [], "k--", lw=1.8, label="Density levels (validation set)")
axs[0].plot([], [], "k-", lw=1.3, label="Density levels (generated samples)")
axs[0].legend(loc="lower left", fontsize=9, frameon=True)
fig.savefig(os.path.join(PASTA, "fig_bpt_validacao_geradas.png"), dpi=200, bbox_inches="tight")
print("FIM", kl, ks)
