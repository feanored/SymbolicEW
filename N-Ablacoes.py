"""
Ablações do modelo final (opção 3), pedidas por R1-8, R2-Q3.6 e R2-Q4.2. Mesmas equações das
médias μ(X); só muda a matriz de covariância usada no sorteio (nada é retreinado):

  completo       Σ(X) = L(X) L(X)ᵀ (modelo do artigo; resultados reaproveitados do G e do L)
  diagonal       N(μ, diag σ²(X)): mesmas variâncias, covariâncias zeradas
  constante      N(μ, Σ₀): uma única Σ para todas as galáxias, igual à covariância dos resíduos
                 Y − μ̂(X) no conjunto de TREINO (75%), sem usar a validação
  deterministico Y = μ(X), sem dispersão

Métricas: as mesmas do artigo (E, W1, KS-2D, D_KL contra a validação e contra a referência
split-half; marginais), correlações globais e condicionais, frações SF/Composta/AGN, e a
variância dos resíduos (gerada vs validação). Mesmas N realizações e mesmos sorteios z.

Uso: python N-Ablacoes.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Saídas: <pasta>/fig_ablacoes_bpt.png e <pasta>/dados/ablacoes/.
"""
import os, sys, json, time, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from metricas_plots import PlotsMetricas, calcula_ocupacao_bpt

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
SAIDA = os.path.join(PASTA, "dados", "ablacoes")
PARES = [(i, j) for i in range(4) for j in range(i)]
VARIANTES = ["completo", "diagonal", "constante", "deterministico"]
ROTULO = {"completo": r"Full model, $\Sigma(\mathbf{X})$", "diagonal": r"Diagonal $\Sigma(\mathbf{X})$",
          "constante": r"Constant $\Sigma_0$", "deterministico": r"Deterministic, $\mathbf{Y}=\mu(\mathbf{X})$"}


def carrega(arq, nome):
    spec = importlib.util.spec_from_file_location(nome, arq)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def realiza(r, cfg, mu, A, V4):
    sys.path.insert(0, os.getcwd())
    return carrega("G-AnaliseEnxuta.py", "G").uma_realizacao(r, cfg, mu, A, V4)


def amostra(mu, A, seed):
    z = np.random.default_rng(seed).standard_normal(mu.shape)
    return mu + np.einsum("nij,nj->ni", A, z)


def main():
    os.makedirs(SAIDA, exist_ok=True)
    G = carrega("G-AnaliseEnxuta.py", "G")
    cfg = dict(G.PADRAO); cfg.update(json.load(open(os.path.join(PASTA, "dados", "config.json"), encoding="utf-8")))
    N = cfg["n_realizacoes"]
    p = PlotsMetricas(); L = p.targets[:4]
    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    train, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
    X = test[p.features].to_numpy(np.float64); V4 = test[L].to_numpy(np.float64)
    g = G.Gerador(PASTA, cfg, p, X)
    mu, A = g.mu, g.A
    n = len(mu)

    # matrizes A (amostra = μ + A z) de cada variante
    S_full = A @ np.transpose(A, (0, 2, 1))
    A_diag = np.zeros_like(A)
    for i in range(4):
        A_diag[:, i, i] = np.sqrt(S_full[:, i, i])
    mdir = os.path.join(PASTA, cfg["modelos"])
    import pickle
    Xtr = train[p.features].to_numpy(np.float64); Ytr = train[L].to_numpy(np.float64)
    mu_tr = np.column_stack([pickle.load(open(os.path.join(mdir, f"{l}_all_mean.pkl"), "rb")).predict(Xtr) for l in L])
    Sigma0 = np.cov((Ytr - mu_tr).T)
    A_const = np.broadcast_to(np.linalg.cholesky(Sigma0), (n, 4, 4)).copy()
    mats = {"completo": A, "diagonal": A_diag, "constante": A_const, "deterministico": np.zeros_like(A)}
    np.save(os.path.join(SAIDA, "Sigma0_treino.npy"), Sigma0)

    # 1) métricas do artigo (as do modelo completo já existem no realizacoes.csv do G)
    rpath = os.path.join(SAIDA, "realizacoes_ablacoes.csv")
    R = pd.read_csv(rpath) if os.path.exists(rpath) else pd.DataFrame(columns=["variante", "realizacao"])
    if not (R.variante == "completo").any():
        Rg = pd.read_csv(os.path.join(PASTA, "dados", "realizacoes.csv")).assign(variante="completo")
        R = pd.concat([R, Rg], ignore_index=True)
    t0, feitas = time.time(), 0
    tot = sum(1 for v in VARIANTES for r in range(N) if not ((R.variante == v) & (R.realizacao == r)).any())
    for v in VARIANTES:
        faltam = [r for r in range(N) if not ((R.variante == v) & (R.realizacao == r)).any()]
        for k in range(0, len(faltam), 20):
            lote = faltam[k:k + 20]
            rows = Parallel(n_jobs=cfg["n_jobs"])(delayed(realiza)(r, cfg, mu, mats[v], V4) for r in lote)
            R = pd.concat([R, pd.DataFrame(rows).assign(variante=v)], ignore_index=True)
            R.to_csv(rpath, index=False)
            feitas += len(lote); el = time.time() - t0
            print(f"{v}: {feitas}/{tot} realizações | decorrido {el/60:.1f} min | faltam ~{el/feitas*(tot-feitas)/60:.1f} min", flush=True)

    # 2) correlações, frações e variância dos resíduos (baratos; todas as variantes, mesmos z)
    Cv, Cvr = spearmanr(V4).correlation, spearmanr(V4 - mu).correlation
    var_val = (V4 - mu).var(axis=0, ddof=1)
    occ_v = calcula_ocupacao_bpt(V4[:, 0] - V4[:, 1], V4[:, 2] - V4[:, 3])
    cpath = os.path.join(SAIDA, "correlacoes_ocupacao_ablacoes.csv")
    if os.path.exists(cpath):
        C = pd.read_csv(cpath)
    else:
        rows = []
        for v in VARIANTES:
            for r in range(N):
                s = amostra(mu, mats[v], cfg["seed_base"] + r)
                row = dict(variante=v, realizacao=r)
                Cs = spearmanr(s).correlation
                row["Delta_glob"] = float(sum(abs(Cs[i, j] - Cv[i, j]) for i, j in PARES))
                if v != "deterministico":
                    Csr = spearmanr(s - mu).correlation
                    row["Delta_res"] = float(sum(abs(Csr[i, j] - Cvr[i, j]) for i, j in PARES))
                for i, j in PARES:
                    row[f"glob_{i}{j}"] = Cs[i, j]
                row.update({f"var_res_{k}": float(x) for k, x in enumerate((s - mu).var(axis=0, ddof=1))})
                row.update({f"occ_{c}": x for c, x in calcula_ocupacao_bpt(s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]).items()})
                rows.append(row)
                if v == "deterministico":
                    break                      # sem aleatoriedade: uma realização basta
        C = pd.DataFrame(rows); C.to_csv(cpath, index=False)

    # 3) resumo
    res = {"n_realizacoes": N, "validacao": {"ocupacao": occ_v, "var_residuos": var_val.tolist(),
                                             "glob": {f"{i}{j}": float(Cv[i, j]) for i, j in PARES}},
           "Sigma0": Sigma0.tolist(), "variantes": {}}
    nulo = R[R.variante == "completo"]
    res["nulo_split_half"] = {k: dict(media=float(nulo[f"nulo_{k}"].mean()), dp=float(nulo[f"nulo_{k}"].std(ddof=1)))
                              for k in ["E", "W", "KS2D", "KL"]}
    for v in VARIANTES:
        rv, cv = R[R.variante == v], C[C.variante == v]
        e = {}
        for k in ["E", "W", "KS2D", "KL"]:
            e[f"{k}"] = float(rv[f"completo_{k}"].mean()); e[f"{k}_dp"] = float(rv[f"completo_{k}"].std(ddof=1))
            e[f"{k}_meio"] = float(rv[f"modelo_meio_{k}"].mean())
            e[f"z_{k}"] = float((np.median(rv[f"modelo_meio_{k}"]) - nulo[f"nulo_{k}"].mean()) / nulo[f"nulo_{k}"].std(ddof=1))
        for m in ["nii", "ha", "oiii", "hb"]:
            e[f"marg_{m}_KS"] = float(rv[f"marg_{m}_KS_D"].mean())
        for c in ["Delta_glob", "Delta_res"] + [f"occ_{x}" for x in ["SF", "Composite", "AGN"]] + [f"var_res_{k}" for k in range(4)]:
            if c in cv and cv[c].notna().any():
                e[c] = float(cv[c].mean()); e[c + "_dp"] = float(cv[c].std(ddof=1)) if len(cv) > 1 else 0.0
        e.update({f"glob_{i}{j}": float(cv[f"glob_{i}{j}"].mean()) for i, j in PARES})
        res["variantes"][v] = e
    json.dump(res, open(os.path.join(SAIDA, "resumo_ablacoes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # 4) figura: BPT de cada variante (mesmo sorteio da realização mediana), contornos da validação
    rmed = json.load(open(os.path.join(PASTA, "dados", "resumo.json"), encoding="utf-8"))["realizacao_mediana"]
    vx, vy = V4[:, 0] - V4[:, 1], V4[:, 2] - V4[:, 3]
    fig, axs = plt.subplots(2, 2, figsize=(10, 8.6), sharex=True, sharey=True)
    for ax, v in zip(axs.ravel(), VARIANTES):
        s = amostra(mu, mats[v], cfg["seed_base"] + rmed)
        sx, sy = s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]
        plt.sca(ax)
        ax.scatter(sx, sy, s=2, color="red", alpha=0.25, edgecolors="none", label="Generated samples", rasterized=True)
        p.curvas_densidade_norm(vx, vy, cor="blue", linestyle="--", label="Density levels (validation set)")
        p.curvas_densidade_norm(sx, sy, cor="black", linestyle="-", label="Density levels (generated samples)")
        occ = calcula_ocupacao_bpt(sx, sy)
        p.plot_KeKa()
        ax.set_xlim(-2, 1); ax.set_ylim(-1.5, 1.4); ax.grid(True, alpha=0.2)
        e = res["variantes"][v]
        ax.set_title(f"{ROTULO[v]}\n" + r"$D_{\rm KS}$ = %.3f, comp. %.1f%%, AGN %.1f%%" % (e["KS2D"], e["occ_Composite"], e["occ_AGN"]),
                     fontsize=11)
    for ax in axs[1]:
        ax.set_xlabel(r"$\log_{10}$([NII] / H$\alpha$)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\log_{10}$([OIII] / H$\beta$)")
    axs[0, 0].legend(loc="lower left", fontsize=8, markerscale=4)
    for ax in axs[:, 1]:
        ax.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(PASTA, "fig_ablacoes_bpt.png"), dpi=200)
    plt.close(fig)

    tab = pd.DataFrame({v: {k: res["variantes"][v].get(k) for k in
                            ["KS2D", "KL", "E", "W", "z_KS2D", "z_KL", "z_E", "z_W", "Delta_glob", "Delta_res",
                             "occ_SF", "occ_Composite", "occ_AGN", "var_res_0", "var_res_1", "var_res_2", "var_res_3",
                             "marg_nii_KS", "marg_ha_KS", "marg_oiii_KS", "marg_hb_KS"]} for v in VARIANTES})
    tab.to_csv(os.path.join(SAIDA, "tabela_ablacoes.csv"))
    pd.set_option("display.width", 200)
    print(tab.round(4).to_string())
    print("validação: ocupação", {k: round(x, 2) for k, x in occ_v.items()}, "var resíduos", np.round(var_val, 4))
    print("nulo split-half:", res["nulo_split_half"])
    print("FIM", flush=True)


if __name__ == "__main__":
    main()
