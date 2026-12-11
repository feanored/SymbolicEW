"""
Análise estatística "enxuta" (versão revisada do artigo) para um conjunto de
estimadores Operon. Tudo é configurado por <pasta>/dados/config.json:

    python G-AnaliseEnxuta.py results/opcao1_modelos_atuais

Etapas (cada uma salva o resultado e é pulada se já existir):
 1. Diagnóstico de Σ(X) no conjunto de validação (correções, |ρ| > 1, σ < 0).
 2. N realizações independentes da Normal 4D (seed própria e reproduzível):
    - comparação completa (validação inteira vs amostras), como no artigo;
    - referência nula split-half: metade A da validação vs metade B da validação;
    - modelo com o mesmo tamanho: metade A da validação vs amostras da metade B.
    Métricas: energy distance E, Wasserstein W1, KS-2D D, D_KL; marginais KS 1D
    (sem binagem) e χ² de duas amostras. Sem permutações.
 3. p-valores por permutação (só energia e Wasserstein) em poucas realizações,
    com sensibilidade ao tamanho da sub-amostra. Não se faz média de p-valores.
 4. Realização mediana (pelo KS-2D completo): amostras + figura estilo Fig. 3.
 5. Figuras (KDE, modelo vs nulo, marginais, BPT por aZmass) na raiz da pasta;
    dados brutos e resumo.json em <pasta>/dados/; RESUMO.md curto;
    PARAGRAFOS_ARTIGO.md (texto pronto para o artigo, com os números).
"""
import os, sys, json, time, pickle
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import ks_2samp, chi2 as chi2_dist
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from metricas_plots import (PlotsMetricas, T, ks_test_2d, kl_divergence_2d,
                            wasserstein_test, energy_test)

PADRAO = {
    "nome": "opcao",
    "descricao": "",
    "tipo": "cov",                      # "cov" (14 estimadores de média/σ/cov) ou "cholesky"
    "modelos": "operon",                # subpasta com os pickles
    "n_realizacoes": 200,
    "seed_base": 20260000,
    "n_jobs": 6,
    "ks2d_nmax": 2000,
    "kl_bins": 100, "kl_xlim": [-2, 1], "kl_ylim": [-1.5, 1.4],
    "energia_nmax": 1000,
    "wass_nmax": 250,
    "marg_bins": 100,
    "perm_realizacoes": 10,
    "perm_n": 199,
    "perm_energia_ns": [250, 500, 1000],
    "perm_wass_ns": [250],
    "geracoes": None,                   # None = modelos originais (parada por max_evaluations); 100 = retreino
}


# --------------------------------------------------------------------------- utilidades
def energy_distance(X, Y):
    """Energy distance não escalonada: 2E|X-Y| - E|X-X'| - E|Y-Y'| (Székely & Rizzo)."""
    return float(2 * cdist(X, Y).mean() - pdist(X).mean() - pdist(Y).mean())


def sub(rng, n, nmax):
    return np.arange(n) if n <= nmax else rng.choice(n, nmax, replace=False)


def metricas_2d(x1, y1, x2, y2, rng, cfg):
    s = int(rng.integers(0, 2**31 - 1))
    D = ks_test_2d(x1, y1, x2, y2, n_max=cfg["ks2d_nmax"], n_perm=0, random_state=s, n_jobs=1)["D"]
    kl = kl_divergence_2d(x1, y1, x2, y2, bins=cfg["kl_bins"], xlim=tuple(cfg["kl_xlim"]), ylim=tuple(cfg["kl_ylim"]))
    i1, i2 = sub(rng, len(x1), cfg["energia_nmax"]), sub(rng, len(x2), cfg["energia_nmax"])
    E = energy_distance(np.column_stack([x1[i1], y1[i1]]), np.column_stack([x2[i2], y2[i2]]))
    W = wasserstein_test(x1, y1, x2, y2, n_max=cfg["wass_nmax"], n_perm=0, random_state=s + 1, n_jobs=1)["wasserstein"]
    return dict(E=E, W=W, KS2D=D, KL=kl)


def chi2_duas_amostras(r, s, bins):
    """χ² de duas amostras binadas (Press et al. 2007, eq. 14.3.3), bins com R_i+S_i>0."""
    edges = np.linspace(min(r.min(), s.min()), max(r.max(), s.max()), bins + 1)
    R, _ = np.histogram(r, edges); S, _ = np.histogram(s, edges)
    m = (R + S) > 0
    R, S = R[m].astype(float), S[m].astype(float)
    a, b = np.sqrt(S.sum() / R.sum()), np.sqrt(R.sum() / S.sum())
    c2 = float(np.sum((a * R - b * S) ** 2 / (R + S)))
    nb = int(m.sum()); dof = nb - 1
    return c2, nb, dof, float(chi2_dist.sf(c2, dof))


# --------------------------------------------------------------------------- modelo
class Gerador:
    """Pré-calcula μ(X) e a matriz A(X) tal que amostra = μ + A z, z ~ N(0, I)."""

    def __init__(self, pasta, cfg, p, X):
        L = p.targets[:4]; self.L = L
        mdir = os.path.join(pasta, cfg["modelos"])
        ld = lambda f: pickle.load(open(os.path.join(mdir, f + ".pkl"), "rb"))
        n = len(X)
        self.mu = np.column_stack([ld(f"{l}_all_mean").predict(X) for l in L])
        self.diag = {}
        if cfg["tipo"] == "cov":
            std = np.column_stack([ld(f"{l}_all_std").predict(X) for l in L])
            S = np.zeros((n, 4, 4))
            for i in range(4):
                S[:, i, i] = std[:, i] ** 2
            idx = {l: i for i, l in enumerate(L)}
            rho_viol = {}
            for a, b in p.cov_pairs:
                c = ld(f"{a}_{b}_all_cov").predict(X)
                ok = np.isfinite(c)
                S[ok, idx[a], idx[b]] = S[ok, idx[b], idx[a]] = c[ok]
                rho = c / (np.abs(std[:, idx[a]]) * np.abs(std[:, idx[b]]))
                rho_viol[f"{a}|{b}"] = float(np.mean(np.abs(rho) > 1) * 100)
            S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
            S = (S + np.transpose(S, (0, 2, 1))) / 2
            lam, V = np.linalg.eigh(S)
            corr = np.any(lam < 1e-8, axis=1)
            lam = np.maximum(lam, 1e-8)
            self.A = V * np.sqrt(lam)[:, None, :]
            self.diag = dict(pct_matrizes_regularizadas=float(corr.mean() * 100),
                             pct_rho_implicito_maior_que_1=rho_viol,
                             pct_sigma_negativo={l: float(np.mean(std[:, i] < 0) * 100) for i, l in enumerate(L)})
        elif cfg["tipo"] == "cholesky":
            Lm = np.zeros((n, 4, 4))
            for i, l in enumerate(L):
                Lm[:, i, i] = np.exp(ld(f"chol_log_{l}").predict(X))
            for i in range(4):
                for j in range(i):
                    Lm[:, i, j] = ld(f"chol_{L[i]}_{L[j]}").predict(X)
            Lm = np.nan_to_num(Lm, nan=0.0, posinf=0.0, neginf=0.0)
            self.A = Lm
            S = Lm @ np.transpose(Lm, (0, 2, 1))
            lam = np.linalg.eigvalsh(S)
            self.diag = dict(pct_matrizes_regularizadas=0.0,
                             pct_matrizes_nao_PD_numericamente=float(np.mean(lam.min(axis=1) <= 0) * 100),
                             pct_rho_implicito_maior_que_1={f"{a}|{b}": 0.0 for a, b in p.cov_pairs},
                             pct_sigma_negativo={l: 0.0 for l in L})
        else:
            raise ValueError("tipo deve ser 'cov' ou 'cholesky'")

    def amostrar(self, seed):
        z = np.random.default_rng(seed).standard_normal(self.mu.shape)
        return self.mu + np.einsum("nij,nj->ni", self.A, z)


# --------------------------------------------------------------------------- etapas
def uma_realizacao(r, cfg, mu, A, V4):
    seed = cfg["seed_base"] + r
    rng = np.random.default_rng(seed)
    s = mu + np.einsum("nij,nj->ni", A, rng.standard_normal(mu.shape))
    vx, vy = V4[:, 0] - V4[:, 1], V4[:, 2] - V4[:, 3]
    sx, sy = s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]
    n = len(vx); perm = rng.permutation(n); h = n // 2
    a, b = perm[:h], perm[h:2 * h]
    row = dict(realizacao=r, seed=seed)
    for nome, (x1, y1, x2, y2) in {"completo": (vx, vy, sx, sy),
                                    "nulo": (vx[a], vy[a], vx[b], vy[b]),
                                    "modelo_meio": (vx[a], vy[a], sx[b], sy[b])}.items():
        for k, v in metricas_2d(x1, y1, x2, y2, rng, cfg).items():
            row[f"{nome}_{k}"] = v
    nomes = ["nii", "ha", "oiii", "hb"]
    for i, k in enumerate(nomes):
        o, g = V4[:, i], s[:, i]
        c2, nb, dof, _ = chi2_duas_amostras(o, g, cfg["marg_bins"])
        row.update({f"marg_{k}_KS_D": float(ks_2samp(o, g).statistic), f"marg_{k}_chi2": c2, f"marg_{k}_chi2_dof": dof})
    return row


def resumo_col(x):
    x = np.asarray(x, float)
    return dict(media=float(x.mean()), dp=float(x.std(ddof=1)))


def main(pasta):
    cfg = dict(PADRAO)
    os.makedirs(os.path.join(pasta, "dados"), exist_ok=True)
    cpath = os.path.join(pasta, "dados", "config.json")
    if os.path.exists(cpath):
        cfg.update(json.load(open(cpath, encoding="utf-8")))
    json.dump(cfg, open(cpath, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    out = lambda f: os.path.join(pasta, f)                 # saídas para o autor (figuras)
    dat = lambda f: os.path.join(pasta, "dados", f)        # dados brutos / internos
    p = PlotsMetricas(); L = p.targets[:4]
    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    _, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
    X = test[p.features].to_numpy(np.float64); V4 = test[L].to_numpy(np.float64)
    g = Gerador(pasta, cfg, p, X)

    # 1) diagnóstico de Σ
    json.dump(g.diag, open(dat("diagnostico_sigma.json"), "w"), indent=2)
    print("Σ:", g.diag, flush=True)

    # 2) realizações (incremental, em lotes)
    rpath = dat("realizacoes.csv")
    feitas = pd.read_csv(rpath) if os.path.exists(rpath) else pd.DataFrame()
    faltam = [r for r in range(cfg["n_realizacoes"]) if feitas.empty or r not in set(feitas.realizacao)]
    t0 = time.time()
    for i in range(0, len(faltam), 20):
        lote = faltam[i:i + 20]
        rows = Parallel(n_jobs=cfg["n_jobs"])(delayed(uma_realizacao)(r, cfg, g.mu, g.A, V4) for r in lote)
        feitas = pd.concat([feitas, pd.DataFrame(rows)], ignore_index=True)
        feitas.to_csv(rpath, index=False)
        feitas_agora = min(i + 20, len(faltam)); el = time.time() - t0
        eta = el / feitas_agora * (len(faltam) - feitas_agora)
        print(f"realizações: {len(feitas)}/{cfg['n_realizacoes']} | decorrido {el/60:.1f} min | faltam ~{eta/60:.1f} min", flush=True)
    R = feitas.sort_values("realizacao").reset_index(drop=True)

    # 3) permutações (energia e Wasserstein), sem média de p-valores
    ppath = dat("permutacoes.csv")
    P = pd.read_csv(ppath) if os.path.exists(ppath) else pd.DataFrame()
    vx, vy = V4[:, 0] - V4[:, 1], V4[:, 2] - V4[:, 3]
    tp0, nfeitas = time.time(), 0
    pend = [r for r in range(cfg["perm_realizacoes"]) if P.empty or r not in set(P.realizacao)]
    for r in range(cfg["perm_realizacoes"]):
        if not P.empty and r in set(P.realizacao):
            continue
        s = g.amostrar(cfg["seed_base"] + r)
        sx, sy = s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]
        row = dict(realizacao=r, seed=cfg["seed_base"] + r)
        for n in cfg["perm_energia_ns"]:
            e = energy_test(vx, vy, sx, sy, n_max=n, n_perm=cfg["perm_n"], random_state=cfg["seed_base"] + r, n_jobs=12)
            row[f"energia_n{n}_stat"] = e["energy"]; row[f"energia_n{n}_p"] = e["p_value"]
        for n in cfg["perm_wass_ns"]:
            w = wasserstein_test(vx, vy, sx, sy, n_max=n, n_perm=cfg["perm_n"], random_state=cfg["seed_base"] + r, n_jobs=12)
            row[f"wass_n{n}_W"] = w["wasserstein"]; row[f"wass_n{n}_p"] = w["p_value"]
        P = pd.concat([P, pd.DataFrame([row])], ignore_index=True)
        P.to_csv(ppath, index=False)
        nfeitas += 1; el = time.time() - tp0
        print(f"permutações: {nfeitas}/{len(pend)} | decorrido {el/60:.1f} min | faltam ~{el/nfeitas*(len(pend)-nfeitas)/60:.1f} min", flush=True)

    # 4) realização mediana (KS-2D completo) + figura estilo Fig. 3
    rmed = int(R.iloc[(R["completo_KS2D"] - R["completo_KS2D"].median()).abs().argmin()].realizacao)
    s = g.amostrar(cfg["seed_base"] + rmed)
    am = pd.DataFrame(s, columns=L)
    for j, f in enumerate(p.features):
        am[f] = X[:, j]
    am.to_csv(dat("amostras_realizacao_mediana.csv"), index=False)
    sx, sy = s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]
    ksm = dict(D=float(R.loc[R.realizacao == rmed, "completo_KS2D"].iloc[0]))
    # rótulos padronizados pedidos pelo revisor (R2-Q8.6): "validation set" e "generated samples"
    p.plot_kde_diff_bpt(vx, vy, sx, sy, label1="Validation set", label2="Generated samples",
                        titulo="KDE density difference in the BPT diagram (median realization)", ks=ksm)
    # (títulos de figuras sempre em inglês e sem nome de opção; a opção fica só no nome da pasta)
    plt.savefig(out("fig_bpt_kde_diff_mediana.png"), bbox_inches="tight", dpi=150); plt.close("all")

    # 4b) densidades marginais (realização mediana): KS 1D sem binagem e χ² de duas amostras,
    #     bins cobrindo o intervalo conjunto (nenhuma cauda descartada)
    #     (R2-Q4.4: eixo em log10(EW/Å) e validação como contorno "step")
    nomes = {T.nii.value: r"[NII]$\lambda$6584", T.ha.value: r"H$\alpha$",
             T.oiii.value: r"[OIII]$\lambda$5007", T.hb.value: r"H$\beta$"}
    xlab = r"$\log_{10}(\mathrm{EW}/\mathrm{\AA})$"
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    for i, l in enumerate(L):
        o, gm = V4[:, i], s[:, i]
        edges = np.linspace(min(o.min(), gm.min()), max(o.max(), gm.max()), cfg["marg_bins"] + 1)
        ks = ks_2samp(o, gm).statistic
        c2, nb, dof, _ = chi2_duas_amostras(o, gm, cfg["marg_bins"])
        ax = axs[i // 2][i % 2]
        p.histogram_v(pd.Series(gm), "", ax, bins=edges, cor="red", lbl="Generated samples", xlabel=xlab)
        p.histogram_v(pd.Series(o), r"%s: $D_{KS}$ = %.4f, $\chi^2/\nu$ = %.2f" % (nomes.get(l, l), ks, c2 / dof),
                      ax, bins=edges, cor="darkblue", lbl="Validation set", xlabel=xlab, histtype="step")
        moda = edges[np.argmax(np.histogram(o, bins=edges)[0])]          # legenda do lado oposto ao pico
        lado = "upper right" if moda < (edges[0] + edges[-1]) / 2 else "upper left"
        ax.legend(fontsize="large", loc=lado, frameon=False)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.12)   # folga para a legenda não tocar o pico
    plt.tight_layout()
    plt.savefig(out("fig_marginais_mediana.png"), bbox_inches="tight", dpi=150); plt.close("all")

    # 4c) BPT das amostras coloridas por log Z_mass (aZmass), realização mediana
    p.show_bpt(am.assign(**{T.nii_ha.value: sx, T.oiii_hb.value: sy}), "aZmass",
               title="generated samples (Operon estimators)")
    plt.gcf().axes[-1].set_ylabel(r"$\log Z_{\mathrm{mass}}$", rotation=90, labelpad=2)  # barra de cores
    for txt in plt.gcf().axes[0].get_legend().get_texts():
        if txt.get_text() == "Sampled Set":
            txt.set_text("Generated samples")
    plt.savefig(out("fig_bpt_cores_azmass_mediana.png"), bbox_inches="tight", dpi=150); plt.close("all")

    # 5) figura modelo vs nulo
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    rot = {"E": "Energy distance $\\mathcal{E}$", "W": "Wasserstein $W_1$", "KS2D": "KS-2D $D$", "KL": "$D_{\\rm KL}$"}
    for ax, k in zip(axs.ravel(), ["E", "W", "KS2D", "KL"]):
        ax.hist(R[f"nulo_{k}"], bins=30, alpha=0.6, color="gray", label="null: validation half A vs half B")
        ax.hist(R[f"modelo_meio_{k}"], bins=30, alpha=0.6, color="tab:orange", label="model: validation half A vs samples half B")
        ax.set_xlabel(rot[k]); ax.set_ylabel("realizations")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"Two-sample statistics in the BPT plane: model vs split-half null ($N={cfg['n_realizacoes']}$ realizations)")
    fig.tight_layout(); fig.savefig(out("fig_modelo_vs_nulo.png"), dpi=150); plt.close(fig)

    # resumo
    dg = g.diag
    res = {"config": cfg, "realizacao_mediana": rmed,
           "sigma": {"pct_corrigidas": dg["pct_matrizes_regularizadas"],
                     "pct_rho_maior_que_1_ha_hb": dg["pct_rho_implicito_maior_que_1"]["halpha_ew|hbeta_ew"]},
           "metricas": {}, "marginais": {}, "permutacoes": {}}
    for k in ["E", "W", "KS2D", "KL"]:
        res["metricas"][k] = {c: resumo_col(R[f"{c}_{k}"]) for c in ["completo", "nulo", "modelo_meio"]}
        res["metricas"][k]["z"] = float((np.median(R[f"modelo_meio_{k}"]) - R[f"nulo_{k}"].mean()) / R[f"nulo_{k}"].std(ddof=1))
    for k in ["nii", "ha", "oiii", "hb"]:
        res["marginais"][k] = dict(KS_D=float(R[f"marg_{k}_KS_D"].mean()),
                                   chi2_nu=float((R[f"marg_{k}_chi2"] / R[f"marg_{k}_chi2_dof"]).mean()),
                                   n_bins=float((R[f"marg_{k}_chi2_dof"] + 1).mean()))
    for c in P.columns:
        if c.endswith("_p"):
            res["permutacoes"][c] = dict(valores=[float(v) for v in P[c]], min=float(P[c].min()), max=float(P[c].max()),
                                         rejeicoes=int((P[c] < 0.05).sum()))
    json.dump(res, open(dat("resumo.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    escrever_textos(pasta, cfg, res)
    print("FIM", flush=True)


# --------------------------------------------------------------------------- textos
def f3(x): return f"{x:.3f}"
def f4(x): return f"{x:.4f}"


def escrever_textos(pasta, cfg, res):
    M, Pm, sg, MG = res["metricas"], res["permutacoes"], res["sigma"], res["marginais"]
    N = cfg["n_realizacoes"]
    ms = lambda k, c="completo": f"{f4(M[k][c]['media'])} \\pm {f4(M[k][c]['dp'])}"
    mt = lambda k, c: f"{f4(M[k][c]['media'])} ± {f4(M[k][c]['dp'])}"
    pe = {n: Pm.get(f"energia_n{n}_p") for n in cfg["perm_energia_ns"]}
    pw = {n: Pm.get(f"wass_n{n}_p") for n in cfg["perm_wass_ns"]}
    faixa = lambda d: f"{d['min']:.3f}--{d['max']:.3f}" if d else "n/a"
    rej = lambda d: f"{d['rejeicoes']}/{len(d['valores'])}" if d else "n/a"
    LN = {"nii": "[NII]", "ha": "Hα", "oiii": "[OIII]", "hb": "Hβ"}

    # ---------------- RESUMO.md (português, curto, para o autor / orientador)
    linhas = [f"# {cfg['nome']}", "", cfg.get("descricao", ""), "",
              f"Matrizes Σ que precisaram de correção: **{sg['pct_corrigidas']:.1f}%**; "
              f"correlação implícita |ρ| > 1 em Hα–Hβ: **{sg['pct_rho_maior_que_1_ha_hb']:.1f}%**.", "",
              f"## Plano BPT ({N} realizações, média ± DP)", "",
              "| Métrica | Modelo, amostra inteira | Modelo, metade | Ruído (metade A vs B) | z |", "|---|---|---|---|---|"]
    for k, nome in [("KS2D", "KS-2D"), ("KL", "D_KL"), ("E", "Energia"), ("W", "Wasserstein W1")]:
        linhas.append(f"| {nome} | {mt(k, 'completo')} | {mt(k, 'modelo_meio')} | {mt(k, 'nulo')} | {M[k]['z']:.1f} |")
    linhas += ["", "z = quantos desvios-padrão do ruído o modelo fica acima do ruído (0 seria indistinguível de dados reais).", "",
               "Permutações (rejeições de H0 a 5% em 10 realizações): energia "
               + ", ".join(f"{rej(pe[n])} (n={n})" for n in cfg["perm_energia_ns"]) + "; Wasserstein "
               + ", ".join(f"{rej(pw[n])} (n={n})" for n in cfg["perm_wass_ns"]) + ".", "",
               "## Marginais (média das realizações)", "", "| Linha | D_KS | χ²/ν |", "|---|---|---|"]
    for k, v in MG.items():
        linhas.append(f"| {LN[k]} | {f4(v['KS_D'])} | {v['chi2_nu']:.2f} |")
    linhas += ["", "## Arquivos", "",
               "- `PARAGRAFOS_ARTIGO.md` + `referencias_novas.bib`: para colar no artigo.",
               "- `fig_bpt_kde_diff_mediana.png` (Fig. 3), `fig_modelo_vs_nulo.png` (Fig. 5), "
               "`fig_marginais_mediana.png`, `fig_bpt_cores_azmass_mediana.png`: realização mediana.",
               "- `operon/`: modelos treinados. `dados/`: configuração, dados brutos e logs."]
    if os.path.exists(os.path.join(pasta, "fig_curva_geracoes.png")):
        linhas.append("- `fig_curva_geracoes.png`: R² de treino e validação vs nº de gerações e tempo de treino "
                      "(justifica as 100 gerações; gerada por `dados/fig_curva_geracoes.py`).")
    open(os.path.join(pasta, "RESUMO.md"), "w", encoding="utf-8").write("\n".join(linhas) + "\n")

    # ---------------- PARAGRAFOS_ARTIGO.md (inglês, LaTeX, para colar)
    if cfg["tipo"] == "cholesky":
        ref = os.path.join(os.path.dirname(os.path.abspath(pasta)), "opcao1_modelos_atuais", "dados", "diagnostico_sigma.json")
        xx = f"{json.load(open(ref))['pct_matrizes_regularizadas']:.1f}" if os.path.exists(ref) else "59.1"
        sig_par = r"""\paragraph{Positive-definite covariance parameterization.}
Rather than regressing the six covariances and four standard deviations independently, which does not guarantee a valid covariance matrix,
we parameterize $\Sigma(\mathbf{X})$ through its Cholesky factor, $\Sigma(\mathbf{X}) = L(\mathbf{X})\,L(\mathbf{X})^{\top}$, with $L$ lower
triangular \citep{PinheiroBates1996}. In each LHS cell we compute the sample covariance (with the same $k-1$ normalization for all entries)
and its Cholesky factor; Operon then learns $\log L_{ii}(\mathbf{X})$ for the four diagonal terms, which enforces $L_{ii}>0$, and
$L_{ij}(\mathbf{X})$ ($i>j$) for the six off-diagonal terms, with the same configuration used for the means. Any output of the ten
estimators therefore yields a symmetric positive-definite $\Sigma(\mathbf{X})$, so no eigenvalue regularization is needed
(0\% of the matrices in the validation set require correction, compared with """ + xx + r"""\% in the unconstrained parameterization),
and implied correlations are bounded by construction, $|\rho_{ij}|\le 1$."""
    else:
        sig_par = r"""\paragraph{Covariance regularization.}
The fourteen estimators are trained independently, so the predicted $\Sigma(\mathbf{X})$ is not guaranteed to be positive definite.
Before sampling, every predicted matrix is symmetrized and its eigenvalues are floored at $10^{-8}$; this correction is needed for
""" + f"{sg['pct_corrigidas']:.1f}" + r"""\% of the validation galaxies, and the implied correlation exceeds unity in absolute value for
""" + f"{sg['pct_rho_maior_que_1_ha_hb']:.1f}" + r"""\% of them for the H$\alpha$--H$\beta$ pair.
We report these fractions as a diagnostic of the independent-estimator approach and discuss a positive-definite (Cholesky)
parameterization as the natural remedy in Sect.~\ref{sec:discussion}."""

    if cfg.get("geracoes"):
        ger_par = r"""\paragraph{Number of generations.}
In pyoperon a run stops when either the maximum number of generations or the budget of objective-function evaluations
(\texttt{max\_evaluations}, default $10^6$) is reached. Because every individual is refined by Levenberg--Marquardt local
optimization, which consumes evaluations, the default budget ends a run after only 6--12 generations. We therefore raised the budget
to $10^9$, so that the number of generations is the effective stopping criterion, and chose it from a validation curve
(Fig.~\ref{fig:generations}): we trained all fourteen estimators of the mean/standard-deviation/covariance set with 25, 50, 100 and 200 generations and computed the out-of-sample $R^2$ on
the LHS cells of the validation set. The mean validation $R^2$ rises from 0.495 (25 generations) to 0.503 (50) and 0.529 (100),
and does not increase further at 200 generations (0.529; individual changes between $-0.035$ and $+0.023$), while the
training time roughly doubles with each doubling of the number of generations. We therefore adopt """ + str(cfg["geracoes"]) + r""" generations for all estimators""" + (
            r""", including the ten Cholesky-factor estimators.""" if cfg["tipo"] == "cholesky" else ".")
    else:
        ger_par = r"""\paragraph{Number of generations.}
In pyoperon a run stops when either the maximum number of generations or the budget of objective-function evaluations
(\texttt{max\_evaluations}, default $10^6$) is reached. Because every individual is refined by Levenberg--Marquardt local
optimization, which consumes evaluations, the default budget was exhausted after only 6--12 generations in our runs, well before
the nominal limit; the number of generations reported in Table~1 is the effective one."""

    tok = {
        "NOME": cfg["nome"], "N": str(N), "ENMAX": str(cfg["energia_nmax"]), "WNMAX": str(cfg["wass_nmax"]),
        "KSNMAX": str(cfg["ks2d_nmax"]), "KLB": str(cfg["kl_bins"]),
        "KLX0": str(cfg["kl_xlim"][0]), "KLX1": str(cfg["kl_xlim"][1]), "KLY0": str(cfg["kl_ylim"][0]), "KLY1": str(cfg["kl_ylim"][1]),
        "PERMN": str(cfg["perm_n"]), "PERMR": str(cfg["perm_realizacoes"]), "MB": str(cfg["marg_bins"]),
        "ENS": ", ".join(str(x) for x in cfg["perm_energia_ns"]), "WNS": ", ".join(str(x) for x in cfg["perm_wass_ns"]),
        "SIGPAR": sig_par, "GERPAR": ger_par,
        "MKS": ", ".join(f"{MG[k]['KS_D']:.3f}" for k in ["nii", "ha", "oiii", "hb"]),
        "MCHI": ", ".join(f"{MG[k]['chi2_nu']:.1f}" for k in ["nii", "ha", "oiii", "hb"]),
        "MNB": f"{np.mean([MG[k]['n_bins'] for k in MG]):.0f}",
    }
    for k in ["E", "W", "KS2D", "KL"]:
        for c, suf in [("completo", ""), ("nulo", "_NULO"), ("modelo_meio", "_MOD")]:
            tok[f"{k}{suf}"] = ms(k, c)
        tok[f"Z_{k}"] = f"{M[k]['z']:.0f}"
    tok["EPERM"] = ", ".join(f"{faixa(pe.get(n))} ($n={n}$; {rej(pe.get(n))} rejections)" for n in cfg["perm_energia_ns"])
    tok["WPERM"] = ", ".join(f"{faixa(pw.get(n))} ($n={n}$; {rej(pw.get(n))} rejections)" for n in cfg["perm_wass_ns"])
    txt = TEMPLATE
    for k in sorted(tok, key=len, reverse=True):
        txt = txt.replace(f"@@{k}@@", tok[k])
    open(os.path.join(pasta, "PARAGRAFOS_ARTIGO.md"), "w", encoding="utf-8").write(txt)
    open(os.path.join(pasta, "referencias_novas.bib"), "w", encoding="utf-8").write(BIB)


TEMPLATE = r"""% =====================================================================
% Parágrafos prontos para o artigo: @@NOME@@
% Gerado automaticamente por G-AnaliseEnxuta.py. Referências novas em referencias_novas.bib.
% =====================================================================

% ---------- Sec. 3 (métodos), configuração do Operon (R2-Q2.9) ----------
@@GERPAR@@

% ---------- Sec. 3 (métodos), covariância (R1-10, R2-Q3.6) ----------
@@SIGPAR@@

% ---------- Sec. 3.6 (métodos), estatísticas (R2-Q2.6, R2-Q3.1, R2-Q8.1) ----------
\paragraph{Two-sample statistics in the BPT plane.}
We compare the validation set and the generated samples in the
$(\log[\mathrm{NII}]/\mathrm{H}\alpha,\log[\mathrm{OIII}]/\mathrm{H}\beta)$ plane with four complementary statistics.
(i) The energy distance \citep{Szekely2004,SzekelyRizzo2013},
$\mathcal{E} = 2\,\mathbb{E}\lVert\mathbf{x}-\mathbf{y}\rVert - \mathbb{E}\lVert\mathbf{x}-\mathbf{x}'\rVert - \mathbb{E}\lVert\mathbf{y}-\mathbf{y}'\rVert$,
estimated on random sub-samples of @@ENMAX@@ points per cloud, which vanishes if and only if the two distributions coincide.
(ii) The first-order Wasserstein (earth mover's) distance $W_1$ with Euclidean ground cost \citep{Rubner2000,Villani2009}, computed
exactly by linear programming on sub-samples of @@WNMAX@@ points per cloud.
(iii) The two-dimensional Kolmogorov--Smirnov distance $D_{\mathrm{KS}}$ \citep{Peacock1983,Fasano1987}, the largest difference between the
fractions of the two samples in any of the four quadrants defined by any data point, on sub-samples of @@KSNMAX@@ points.
(iv) The Kullback--Leibler divergence $D_{\mathrm{KL}}(P_{\mathrm{val}}\Vert Q_{\mathrm{gen}})$ between two-dimensional histograms of
$@@KLB@@\times@@KLB@@$ bins over $[@@KLX0@@,@@KLX1@@]\times[@@KLY0@@,@@KLY1@@]$, with a floor of $10^{-9}$ added to empty bins.

% ---------- Sec. 3.6, variabilidade e escala de referência (R2-Q3.2, R1-9, R2-Q3.1) ----------
\paragraph{Monte Carlo variability and a split-half reference scale.}
Because the generated cloud is itself random, each statistic is computed over $N=@@N@@$ independent realizations of the conditional
normal model, each drawn with its own pseudo-random seed, and we quote the mean $\pm$ standard deviation over realizations;
the figures show the realization with the median KS-2D distance rather than the best one. To give these numbers a scale, in each
realization we split the validation set at random into two halves $A$ and $B$ and compute the same statistics between $A$ and $B$
\citep[a resampling approach in the spirit of][]{Efron1993}; this is the value expected for a perfect generator, since $B$ is an
independent draw of real data. We also compare $A$ with the generated samples of the complementary galaxies $B$, so that model and
reference are evaluated with identical sample sizes, which matters because some statistics (notably the histogram-based $D_{\mathrm{KL}}$)
depend on the sample size. We summarize the comparison by
$z=(\tilde{s}_{\mathrm{model}}-\bar{s}_{\mathrm{null}})/\sigma_{\mathrm{null}}$, the median model statistic minus the mean reference
statistic in units of the reference standard deviation; $z\approx0$ would indicate a generated cloud as close to the validation set as
an independent half of the real data.

% ---------- Sec. 3.6, testes de permutação (R2-Q3.1) ----------
\paragraph{Permutation tests.}
For the energy and Wasserstein statistics we also report permutation $p$-values, obtained by shuffling the validation/generated labels
@@PERMN@@ times and computing $p=(b+1)/(m+1)$, where $b$ is the number of permuted statistics at least as large as the observed one
and $m$ the number of permutations \citep{PhipsonSmyth2010}. These tests are run on @@PERMR@@ realizations and for
sub-sample sizes $n\in\{@@ENS@@\}$ (energy) and $n\in\{@@WNS@@\}$ (Wasserstein); each $p$-value is
reported individually and $p$-values are never averaged. Since failing to reject $H_0$ does not establish equivalence, and any
systematic difference becomes detectable for large enough $n$, the $p$-values are interpreted jointly with the effect sizes and with the
split-half reference scale above.

% ---------- Sec. 3.6, marginais (R2-Q3.3) ----------
\paragraph{One-dimensional marginals.}
For each emission line we use the unbinned two-sample Kolmogorov--Smirnov statistic and the two-sample $\chi^2$ for
binned data, $\chi^2=\sum_i \left(\sqrt{S/R}\,R_i-\sqrt{R/S}\,S_i\right)^2/(R_i+S_i)$ \citep[][Sect.~14.3]{NumericalRecipes2007}, where $R_i$
and $S_i$ are the observed and generated counts in bin $i$, $R$ and $S$ their totals, the sum runs over all bins with $R_i+S_i>0$
(@@MB@@ equal-width bins spanning the pooled range, so that no tail is discarded), and the number of degrees of freedom $\nu$ is the number of
such bins minus one.

% ---------- Sec. 4 (resultados): números desta opção ----------
\paragraph{Results.}
Over @@N@@ realizations, the generated and validation clouds in the BPT plane give
$\mathcal{E}=@@E@@$, $W_1=@@W@@$, $D_{\mathrm{KS}}=@@KS2D@@$ and $D_{\mathrm{KL}}=@@KL@@$
(mean $\pm$ standard deviation). For two independent halves of the validation set the same statistics are
$\mathcal{E}=@@E_NULO@@$, $W_1=@@W_NULO@@$, $D_{\mathrm{KS}}=@@KS2D_NULO@@$ and $D_{\mathrm{KL}}=@@KL_NULO@@$,
while the model evaluated at the same sample size gives
$\mathcal{E}=@@E_MOD@@$, $W_1=@@W_MOD@@$, $D_{\mathrm{KS}}=@@KS2D_MOD@@$ and $D_{\mathrm{KL}}=@@KL_MOD@@$,
that is, $z=@@Z_E@@$, @@Z_W@@, @@Z_KS2D@@ and @@Z_KL@@ for $\mathcal{E}$, $W_1$, $D_{\mathrm{KS}}$ and $D_{\mathrm{KL}}$.
The permutation $p$-values of the energy test range over @@EPERM@@, and those of the Wasserstein test over @@WPERM@@.
For the marginals of [NII], H$\alpha$, [OIII] and H$\beta$ we obtain $D_{\mathrm{KS}}=@@MKS@@$ and $\chi^2/\nu=@@MCHI@@$
(means over realizations; $\nu+1\approx@@MNB@@$ non-empty bins).
"""


BIB = r"""% Referências novas usadas em PARAGRAFOS_ARTIGO.md (conferir antes de submeter).
% Já existentes em referencias.bib: Szekely2004, SzekelyRizzo2013, Villani2009, Rubner2000, NumericalRecipes2007.

@article{Peacock1983,
  author  = {Peacock, J. A.},
  title   = {Two-dimensional goodness-of-fit testing in astronomy},
  journal = {Monthly Notices of the Royal Astronomical Society},
  volume  = {202},
  number  = {3},
  pages   = {615--627},
  year    = {1983},
  doi     = {10.1093/mnras/202.3.615}
}

@article{Fasano1987,
  author  = {Fasano, G. and Franceschini, A.},
  title   = {A multidimensional version of the {K}olmogorov--{S}mirnov test},
  journal = {Monthly Notices of the Royal Astronomical Society},
  volume  = {225},
  number  = {1},
  pages   = {155--170},
  year    = {1987},
  doi     = {10.1093/mnras/225.1.155}
}

@article{PhipsonSmyth2010,
  author  = {Phipson, Belinda and Smyth, Gordon K.},
  title   = {Permutation {P}-values should never be zero: calculating exact {P}-values when permutations are randomly drawn},
  journal = {Statistical Applications in Genetics and Molecular Biology},
  volume  = {9},
  number  = {1},
  pages   = {Article 39},
  year    = {2010},
  doi     = {10.2202/1544-6115.1585}
}

@book{Efron1993,
  author    = {Efron, Bradley and Tibshirani, Robert J.},
  title     = {An Introduction to the Bootstrap},
  publisher = {Chapman \& Hall},
  address   = {New York},
  year      = {1993}
}

@article{PinheiroBates1996,
  author  = {Pinheiro, Jos{\'e} C. and Bates, Douglas M.},
  title   = {Unconstrained parametrizations for variance-covariance matrices},
  journal = {Statistics and Computing},
  volume  = {6},
  number  = {3},
  pages   = {289--296},
  year    = {1996},
  doi     = {10.1007/BF00140873}
}
"""

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/opcao1_modelos_atuais")
