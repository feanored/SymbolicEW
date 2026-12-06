"""
Figura da curva de gerações (opção 2):
  (a) R² médio de treino e de validação (células LHS) dos 14 estimadores vs nº de gerações;
  (b) tempo de treino por estimador vs nº de gerações (4 estimadores do piloto, 12 threads, sequencial).
Fontes (nesta pasta): tabela_estimadores.csv (100 gerações = modelos de ../operon),
curva_geracoes.csv (piloto, 4 estimadores) e curva_geracoes_14.csv (os outros 10).
Salva ../fig_curva_geracoes.png. Uso (na raiz do SymbolicEW):
    python results/opcao2_100ger/dados/fig_curva_geracoes.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
ESCOLHA = 100
COR_TR, COR_VAL, TXT = "#257de0", "#f47230", "#333333"

tab = pd.read_csv(os.path.join(AQUI, "tabela_estimadores.csv"))
novo = tab[tab.modelo == "novo"].rename(columns={"estimador": "alvo", "r2_lhc_treino": "r2_treino", "r2_lhc_val": "r2_val"})
novo = novo.assign(gens=100)[["alvo", "gens", "r2_treino", "r2_val"]]
pil = pd.read_csv(os.path.join(AQUI, "curva_geracoes.csv"))
c14 = pd.read_csv(os.path.join(AQUI, "curva_geracoes_14.csv"))
cols = ["alvo", "gens", "r2_treino", "r2_val"]
todos = pd.concat([novo, pil[pil.gens != 100][cols], c14[cols]], ignore_index=True)
alvos = sorted(novo.alvo)
todos = todos[todos.alvo.isin(alvos)].drop_duplicates(["alvo", "gens"])
cont = todos.groupby("gens").alvo.nunique()
gens = [g for g in sorted(cont.index) if cont[g] == len(alvos)]      # só gerações com os 14
med = todos[todos.gens.isin(gens)].groupby("gens")[["r2_treino", "r2_val"]].mean()
piv = todos.pivot(index="alvo", columns="gens", values="r2_val")
melhor200 = int((piv[200] > piv[100]).sum()) if 200 in piv and 100 in piv else None

plt.rcParams.update({"font.family": "serif", "font.size": 12})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": 0.28})


def estilo(ax, xs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs); ax.set_xticklabels([str(g) for g in xs]); ax.minorticks_off()
    ax.axvline(ESCOLHA, color="#9c9c9c", ls="--", lw=1.2, zorder=0)
    ax.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Generations")


a1.plot(med.index, med.r2_treino, "-o", color=COR_TR, lw=2, ms=9, mec="white", mew=1.5, label="Training")
a1.plot(med.index, med.r2_val, "--s", color=COR_VAL, lw=2, ms=9, mec="white", mew=1.5, label="Validation (LHS cells)")
for g in med.index:
    a1.annotate(f"{med.loc[g, 'r2_val']:.3f}", (g, med.loc[g, "r2_val"]), xytext=(0, 10), textcoords="offset points",
                ha="center", fontsize=10, color=TXT)
estilo(a1, list(med.index))
a1.set_ylabel(r"Mean $R^2$ over the 14 estimators")
a1.set_title(r"(a) Mean $R^2$ of the 14 estimators", fontsize=13, color=TXT)
a1.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=11, frameon=False)
if melhor200 is not None:
    dd = (piv[200] - piv[100]).dropna()
    up, dn = dd[dd > 0], dd[dd <= 0]
    txt = (r"100 $\rightarrow$ 200 generations: mean $\Delta R^2_{\rm val}$ = " + f"{dd.mean():+.4f}" + "\n"
           + f"gains up to +{up.max():.3f} in {len(up)} estimators, losses up to {dn.min():+.3f} in {len(dn)}")
    a1.text(0.0, -0.17, txt, transform=a1.transAxes, ha="left", va="top", fontsize=10, color="#555555")

NOMES = {"oiii_5007_ew_mean": r"Mean of $\log EW$([OIII])", "halpha_ew_std": r"Std. dev. of $\log EW$(H$\alpha$)",
         "cov_halpha_ew_hbeta_ew": r"Cov(H$\alpha$, H$\beta$)", "cov_nii_6584_ew_oiii_5007_ew": r"Cov([NII], [OIII])"}
for (a, nome), m, cz in zip(NOMES.items(), ["o", "s", "^", "D"], ["#1b1b1b", "#555555", "#888888", "#b0b0b0"]):
    d = pil[(pil.alvo == a) & (pil.gens <= 200)].sort_values("gens")
    a2.plot(d.gens, d.segundos / 60, "-" + m, color=cz, lw=1.6, ms=7, mec="white", mew=1.2, label=nome)
estilo(a2, sorted(pil.gens[pil.gens <= 200].unique()))
a2.set_yscale("log", base=2)
a2.set_yticks([1, 2, 4, 8, 16]); a2.set_yticklabels(["1", "2", "4", "8", "16"]); a2.minorticks_off()
a2.set_ylabel("Training time per estimator (min)")
a2.set_title("(b) Training cost (4 representative estimators)", fontsize=13, color=TXT)
a2.legend(loc="upper left", fontsize=9.5, frameon=False)

fig.suptitle("Choice of the number of Operon generations (adopted: 100)", fontsize=14, color=TXT, y=1.01)
out = os.path.join(AQUI, "..", "fig_curva_geracoes.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("gerações com os 14:", gens); print(med.round(4).to_string()); print("val 200 > 100:", melhor200, "/ 14")
print("ok:", os.path.abspath(out))
