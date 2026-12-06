"""
Figura da curva de gerações (opção 3, Cholesky):
  (a) R² médio de treino e de validação (células LHS) dos 13 estimadores (4 médias + 9 elementos de L);
  (b) R² de validação de cada um dos 9 estimadores de Cholesky.
O estimador L_Hβ,[OIII] (chol_hbeta_ew_oiii_5007_ew) fica de fora da figura e das médias: R² de validação
<= 0,13 em todas as gerações (0,007 com 100), ou seja, sem poder preditivo; a exclusão é dita no rodapé.
Fontes: tabela_estimadores_cholesky.csv (100 gerações = modelos de ../operon), curva_geracoes_cholesky.csv
(25/50/200) e, para as 4 médias (idênticas às da opção 2), results/opcao2_100ger/dados.
Salva ../fig_curva_geracoes.png. Uso (na raiz do SymbolicEW):
    python results/opcao3_cholesky_100ger/dados/fig_curva_geracoes.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
OP2 = os.path.join(AQUI, "..", "..", "opcao2_100ger", "dados")
ESCOLHA = 100
COR_TR, COR_VAL, TXT = "#257de0", "#f47230", "#333333"
cols = ["alvo", "gens", "r2_treino", "r2_val"]
EXCLUIDO = "chol_hbeta_ew_oiii_5007_ew"

ch100 = pd.read_csv(os.path.join(AQUI, "tabela_estimadores_cholesky.csv")).rename(
    columns={"estimador": "alvo", "r2_lhc_treino": "r2_treino", "r2_lhc_val": "r2_val"}).assign(gens=100)[cols]
chol = pd.concat([ch100, pd.read_csv(os.path.join(AQUI, "curva_geracoes_cholesky.csv"))[cols]], ignore_index=True)
exc = chol[chol.alvo == EXCLUIDO].set_index("gens").r2_val
chol = chol[chol.alvo != EXCLUIDO]
NCH = chol.alvo.nunique(); NT = NCH + 4

t2 = pd.read_csv(os.path.join(OP2, "tabela_estimadores.csv"))
t2 = t2[t2.modelo == "novo"].rename(columns={"estimador": "alvo", "r2_lhc_treino": "r2_treino", "r2_lhc_val": "r2_val"})
medias = sorted(a for a in t2.alvo if a.endswith("_mean"))
m100 = t2[t2.alvo.isin(medias)].assign(gens=100)[cols]
mcur = pd.concat([pd.read_csv(os.path.join(OP2, f))[cols] for f in ("curva_geracoes.csv", "curva_geracoes_14.csv")])
med4 = pd.concat([m100, mcur[mcur.alvo.isin(medias) & (mcur.gens != 100)]]).drop_duplicates(["alvo", "gens"])

todos = pd.concat([chol, med4], ignore_index=True)
cont = todos.groupby("gens").alvo.nunique()
gens = [g for g in sorted(cont.index) if cont[g] == NT and g <= 200]
med = todos[todos.gens.isin(gens)].groupby("gens")[["r2_treino", "r2_val"]].mean()
piv = chol.pivot(index="alvo", columns="gens", values="r2_val")[gens]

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
a1.plot(med.index, med.r2_val, "--s", color=COR_VAL, lw=2, ms=9, mec="white", mew=1.5, label="Validation")
for g in med.index:
    a1.annotate(f"{med.loc[g, 'r2_val']:.3f}", (g, med.loc[g, "r2_val"]), xytext=(0, 10), textcoords="offset points",
                ha="center", fontsize=10, color=TXT)
estilo(a1, list(med.index))
a1.set_ylabel(rf"Mean $R^2$ over the {NT} estimators (LHS cells)")
a1.set_title(rf"(a) Mean $R^2$ of the {NT} estimators", fontsize=13, color=TXT)
a1.legend(loc="upper left", fontsize=11, frameon=False)
if 200 in piv and 100 in piv:
    dd = (piv[200] - piv[100]).dropna()
    up, dn = dd[dd > 0], dd[dd <= 0]
    txt = (r"Cholesky estimators, 100 $\rightarrow$ 200 generations: mean $\Delta R^2_{\rm val}$ = " + f"{dd.mean():+.4f}"
           + "\n" + f"gains up to +{up.max() if len(up) else 0:.3f} in {len(up)} estimators, "
           + f"losses up to {dn.min() if len(dn) else 0:+.3f} in {len(dn)}" + "\n"
           + r"Not shown: the $L_{\rm H\beta,[OIII]}$ estimator, with no predictive power ($R^2_{\rm val}$ = "
           + ", ".join(f"{exc[g]:.2f}" for g in gens) + " for " + "/".join(str(g) for g in gens) + " generations)")
    a1.text(0.0, -0.17, txt, transform=a1.transAxes, ha="left", va="top", fontsize=10, color="#555555")

COR_DIAG, COR_OFF = "#8f8f8f", "#8f8f8f"          # log L_ii (diagonal) e L_ij (fora da diagonal)
diag = [a for a in piv.index if a.startswith("chol_log_")]
for a, r in piv.iterrows():
    d = a in diag
    a2.plot(gens, r.values, "-" if d else ":", color=COR_DIAG if d else COR_OFF, lw=1.5, marker="o" if d else "^",
            ms=5.5, mec="white", mew=0.8, zorder=2)
a2.plot(gens, piv.mean().values, "--s", color=COR_VAL, lw=2.2, ms=8, mec="white", mew=1.5, zorder=3,
        label=f"Mean of the {NCH} Cholesky estimators")
a2.plot([], [], "-o", color=COR_DIAG, lw=1.5, ms=5.5, mec="white", label=r"$\log L_{ii}$")
a2.plot([], [], ":^", color=COR_OFF, lw=1.5, ms=5.5, mec="white", label=r"$L_{ij}$")
estilo(a2, gens)
a2.set_ylabel(r"Validation $R^2$ (LHS cells)")
a2.set_title(r"(b) Cholesky factor estimators ($\log L_{ii}$, $L_{ij}$)", fontsize=13, color=TXT)
a2.set_ylim(0.0, 0.85)
a2.legend(loc="lower left", fontsize=9.5, frameon=False)

fig.suptitle("Choice of the number of Operon generations, Cholesky parametrization (adopted: 100)",
             fontsize=14, color=TXT, y=1.01)
out = os.path.join(AQUI, "..", "fig_curva_geracoes.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"gerações com os {NT}:", gens); print(med.round(4).to_string())
print(f"média dos {NCH} de Cholesky (val):"); print(piv.mean().round(4).to_string())
print(piv.round(3).to_string()); print("ok:", os.path.abspath(out))
