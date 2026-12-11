"""
Correlações entre as quatro EWs e frações de ocupação do BPT para a versão final (opção 3),
com média ± DP sobre as mesmas N realizações do G-AnaliseEnxuta (mesmas seeds, mesmos sorteios).
Não retreina nada: lê os pickles de <pasta>/operon e o config.json da análise.

Responde a R2-Q4.5 (figura de correlações em uma coluna, com matriz de diferenças),
R2-Q5.6 (números das correlações), R2-Q3.8 (correlações condicionais, dos resíduos Y − μ̂(X))
e R2-Q4.7 / R2-Q5.2 (frações SF/Composta/AGN com ±1σ).

Uso: python L-CorrelacoesOcupacao.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Saídas: <pasta>/fig_correlacoes.png e <pasta>/dados/correlacoes/ (CSV por realização, resumo JSON,
tabelas em LaTeX). Se o CSV das realizações já existir, só refaz figura e tabelas.
"""
import os, sys, json, time, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from metricas_plots import PlotsMetricas, calcula_ocupacao_bpt

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
SAIDA = os.path.join(PASTA, "dados", "correlacoes")
NOMES = [r"[NII]", r"H$\alpha$", r"[OIII]", r"H$\beta$"]          # ordem de p.targets[:4]
NOMES_TEX = [r"[NII]", r"H$\alpha$", r"[OIII]", r"H$\beta$"]
PARES = [(i, j) for i in range(4) for j in range(i)]                  # 6 pares (i > j)
CLASSES = ["SF", "Composite", "AGN"]


def carrega_G():
    spec = importlib.util.spec_from_file_location("G", "G-AnaliseEnxuta.py")
    G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
    return G


def corr(Y):
    return spearmanr(Y).correlation


def pares(C):
    return np.array([C[i, j] for i, j in PARES])


def main():
    os.makedirs(SAIDA, exist_ok=True)
    G = carrega_G()
    cfg = dict(G.PADRAO); cfg.update(json.load(open(os.path.join(PASTA, "dados", "config.json"), encoding="utf-8")))
    p = PlotsMetricas(); L = p.targets[:4]
    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    _, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
    X = test[p.features].to_numpy(np.float64); V4 = test[L].to_numpy(np.float64)
    g = G.Gerador(PASTA, cfg, p, X)
    n = len(V4)

    # validação: correlação global e condicional (resíduos em relação às médias do modelo)
    Cv, Cv_res = corr(V4), corr(V4 - g.mu)
    occ_v = calcula_ocupacao_bpt(V4[:, 0] - V4[:, 1], V4[:, 2] - V4[:, 3])

    csv = os.path.join(SAIDA, "realizacoes_correlacoes.csv")
    if os.path.exists(csv):
        R = pd.read_csv(csv)
    else:
        rows, t0 = [], time.time()
        N = cfg["n_realizacoes"]
        for r in range(N):
            s = g.amostrar(cfg["seed_base"] + r)       # mesmos sorteios das realizações do G
            Cs, Cs_res = corr(s), corr(s - g.mu)
            row = dict(realizacao=r, seed=cfg["seed_base"] + r)
            for k, (i, j) in enumerate(PARES):
                row[f"glob_{i}{j}"] = Cs[i, j]; row[f"res_{i}{j}"] = Cs_res[i, j]
            row.update({f"occ_{c}": v for c, v in calcula_ocupacao_bpt(s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]).items()})
            rows.append(row)
            if (r + 1) % 20 == 0:
                el = time.time() - t0
                print(f"realizações: {r + 1}/{N} | decorrido {el/60:.1f} min | faltam ~{el/(r + 1)*(N - r - 1)/60:.1f} min", flush=True)
        R = pd.DataFrame(rows); R.to_csv(csv, index=False)

    # resumo
    res = {"n_validacao": n, "n_realizacoes": len(R), "pares": [], "ocupacao": {}}
    for i, j in PARES:
        g_ = R[f"glob_{i}{j}"]; r_ = R[f"res_{i}{j}"]
        res["pares"].append(dict(par=f"{L[i]}|{L[j]}", val_glob=float(Cv[i, j]), ger_glob=float(g_.mean()),
                                 ger_glob_dp=float(g_.std(ddof=1)), val_res=float(Cv_res[i, j]),
                                 ger_res=float(r_.mean()), ger_res_dp=float(r_.std(ddof=1))))
    Pd = pd.DataFrame(res["pares"])
    dglob = np.array([np.abs(pares(Cv) - R[[f"glob_{i}{j}" for i, j in PARES]].values[k]).sum() for k in range(len(R))])
    dres = np.array([np.abs(pares(Cv_res) - R[[f"res_{i}{j}" for i, j in PARES]].values[k]).sum() for k in range(len(R))])
    res["Delta_glob"] = dict(media=float(dglob.mean()), dp=float(dglob.std(ddof=1)))
    res["Delta_res"] = dict(media=float(dres.mean()), dp=float(dres.std(ddof=1)))
    res["n_pares_subestimados_glob"] = int((Pd.ger_glob < Pd.val_glob).sum())
    res["n_pares_subestimados_res"] = int((Pd.ger_res < Pd.val_res).sum())
    for c in CLASSES:
        pv = occ_v[c] / 100
        res["ocupacao"][c] = dict(validacao=float(occ_v[c]), validacao_erro_binomial=float(100 * np.sqrt(pv * (1 - pv) / n)),
                                  gerado=float(R[f"occ_{c}"].mean()), gerado_dp=float(R[f"occ_{c}"].std(ddof=1)))
    json.dump(res, open(os.path.join(SAIDA, "resumo_correlacoes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # tabelas LaTeX (inglês, para o artigo)
    lin = [r"\begin{tabular}{l c c c c}", r"\toprule",
           r"Pair & \multicolumn{2}{c}{Global $\rho_{\rm S}$} & \multicolumn{2}{c}{Conditional $\rho_{\rm S}$ (residuals)} \\",
           r" & Validation & Generated & Validation & Generated \\", r"\midrule"]
    for (i, j), q in zip(PARES, res["pares"]):
        lin.append(f"{NOMES_TEX[i]}--{NOMES_TEX[j]} & {q['val_glob']:.3f} & ${q['ger_glob']:.3f} \\pm {q['ger_glob_dp']:.3f}$ & "
                   f"{q['val_res']:.3f} & ${q['ger_res']:.3f} \\pm {q['ger_res_dp']:.3f}$ \\\\")
    lin += [r"\midrule",
            f"$\\Delta$ & \\multicolumn{{2}}{{c}}{{${res['Delta_glob']['media']:.3f} \\pm {res['Delta_glob']['dp']:.3f}$}} & "
            f"\\multicolumn{{2}}{{c}}{{${res['Delta_res']['media']:.3f} \\pm {res['Delta_res']['dp']:.3f}$}} \\\\",
            r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(SAIDA, "tabela_correlacoes.tex"), "w", encoding="utf-8").write("\n".join(lin) + "\n")
    o = res["ocupacao"]
    lin = [r"\begin{tabular}{l c c c}", r"\toprule", r" & SF (\%) & Composite (\%) & AGN (\%) \\", r"\midrule",
           "Validation set & " + " & ".join(f"${o[c]['validacao']:.1f} \\pm {o[c]['validacao_erro_binomial']:.1f}$" for c in CLASSES) + r" \\",
           "Generated samples & " + " & ".join(f"${o[c]['gerado']:.1f} \\pm {o[c]['gerado_dp']:.1f}$" for c in CLASSES) + r" \\",
           r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(SAIDA, "tabela_ocupacao.tex"), "w", encoding="utf-8").write("\n".join(lin) + "\n")

    # figura (uma coluna): triângulo inferior = global, superior = condicional (resíduos)
    Mg = np.full((4, 4), np.nan); Md = np.full((4, 4), np.nan)
    for (i, j), q in zip(PARES, res["pares"]):
        Mg[i, j], Mg[j, i] = q["val_glob"], q["val_res"]
        Md[i, j], Md[j, i] = q["ger_glob"] - q["val_glob"], q["ger_res"] - q["val_res"]
    lim = 0.2   # escala fixa e larga: as diferenças (≤ 0,05) não devem parecer maiores do que são
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), constrained_layout=True)
    for ax, M, vmin, vmax, tit, fmt in ((axs[0], Mg, -1, 1, "Validation set", "{:.2f}"),
                                        (axs[1], Md, -lim, lim, "Generated $-$ validation", "{:+.3f}")):
        cm = matplotlib.colormaps["RdBu_r"].copy(); cm.set_bad("white")
        im = ax.imshow(M, cmap=cm, vmin=vmin, vmax=vmax, origin="upper")
        for i in range(4):
            for j in range(4):
                if i != j:
                    v = M[i, j]
                    cor = "white" if abs(v) > 0.6 * vmax else "black"
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5, color=cor)
        ax.plot([-0.5, 3.5], [-0.5, 3.5], color="0.4", lw=0.8)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(NOMES, fontsize=9); ax.set_yticklabels(NOMES, fontsize=9)
        ax.tick_params(length=0, which="both"); ax.minorticks_off()
        ax.set_title(tit, fontsize=10)
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.ax.tick_params(labelsize=8)
        cb.set_label(r"Spearman $\rho_{\rm S}$" if vmin == -1 else r"$\Delta\rho_{\rm S}$ (generated $-$ validation)", fontsize=9)
        ax.text(0.02, -0.16, "lower: global   upper: conditional (residuals)", transform=ax.transAxes, fontsize=7.5, color="0.3")
    fig.savefig(os.path.join(PASTA, "fig_correlacoes.png"), dpi=200)
    plt.close(fig)

    print(json.dumps({k: res[k] for k in ("Delta_glob", "Delta_res", "n_pares_subestimados_glob",
                                          "n_pares_subestimados_res", "ocupacao")}, indent=1, ensure_ascii=False))
    print(Pd.round(3).to_string())
    print("FIM", flush=True)


if __name__ == "__main__":
    main()
