"""
Acurácia por galáxia e calibração probabilística no conjunto de validação (R2-Q3.11).

Para cada galáxia da validação (25%), o modelo dá μ(X) e Σ(X) = L Lᵀ. Calcula:
  - acurácia pontual de μ: RMSE e R² por linha (comparar com o ajuste independente do Apêndice B);
  - distância de Mahalanobis d² = (y−μ)ᵀ Σ⁻¹ (y−μ), que deve seguir χ²₄ se o modelo for calibrado;
  - cobertura das regiões de 68,3% e 95,4% (conjunta, via χ²₄, e marginal por linha, via ±1σ e ±2σ);
  - log-verossimilhança negativa média (NLL por galáxia).
Mesmo cálculo para as ablações com covariância (diagonal e Σ₀ constante, do N-Ablacoes.py) e para
uma normal 4D global (média e covariância do treino, sem dependência em X), como referência.

Uso: python P-Calibracao.py [pasta]   (padrão: results/opcao3_cholesky_100ger)
Saídas: <pasta>/dados/calibracao/{calibracao.json, tabela_calibracao.csv}, <pasta>/fig_calibracao.png
"""
import os, sys, json, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from metricas_plots import PlotsMetricas

PASTA = sys.argv[1] if len(sys.argv) > 1 else "results/opcao3_cholesky_100ger"
SAIDA = os.path.join(PASTA, "dados", "calibracao"); os.makedirs(SAIDA, exist_ok=True)
spec = importlib.util.spec_from_file_location("G", "G-AnaliseEnxuta.py")
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
cfg = dict(G.PADRAO); cfg.update(json.load(open(os.path.join(PASTA, "dados", "config.json"), encoding="utf-8")))
p = PlotsMetricas(); L = p.targets[:4]
d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
train, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
X = test[p.features].to_numpy(np.float64); Y = test[L].to_numpy(np.float64)
g = G.Gerador(PASTA, cfg, p, X)
mu, A = g.mu, g.A
n = len(Y); R = Y - mu
S_full = A @ np.transpose(A, (0, 2, 1))
Sigma0 = np.load(os.path.join(PASTA, "dados", "ablacoes", "Sigma0_treino.npy"))
Ytr = train[L].to_numpy(np.float64)

modelos = {
    "completo": (mu, S_full),
    "diagonal": (mu, np.einsum("nii->ni", S_full)[:, :, None] * np.eye(4)[None]),
    "constante": (mu, np.broadcast_to(Sigma0, (n, 4, 4))),
    "global_4D": (np.broadcast_to(Ytr.mean(0), (n, 4)), np.broadcast_to(np.cov(Ytr.T), (n, 4, 4))),
}
q68, q95 = chi2.ppf(0.6827, 4), chi2.ppf(0.9545, 4)
alphas = np.linspace(0.01, 0.99, 99)
res, curvas = {}, {}
for nome, (m, S) in modelos.items():
    r = Y - m
    Lc = np.linalg.cholesky(S)
    w = np.linalg.solve(Lc, r[..., None])[..., 0]
    d2 = (w ** 2).sum(1)
    logdet = 2 * np.log(np.einsum("nii->ni", Lc)).sum(1)
    nll = 0.5 * (d2 + logdet + 4 * np.log(2 * np.pi))
    sd = np.sqrt(np.einsum("nii->ni", S))
    zl = r / sd
    e = dict(nll=float(nll.mean()), nll_mediana=float(np.median(nll)),
             cob68=float(np.mean(d2 <= q68) * 100), cob95=float(np.mean(d2 <= q95) * 100),
             d2_mediana=float(np.median(d2)), d2_media=float(d2.mean()))
    for i, l in enumerate(L):
        e[f"cob68_{l}"] = float(np.mean(np.abs(zl[:, i]) <= 1) * 100)
        e[f"cob95_{l}"] = float(np.mean(np.abs(zl[:, i]) <= 2) * 100)
    res[nome] = e
    curvas[nome] = np.array([np.mean(chi2.cdf(d2, 4) <= a) for a in alphas])
    if nome == "completo":
        curvas_marg = {l: np.array([np.mean(np.abs(zl[:, i]) <= norm.ppf(0.5 + a / 2)) for a in alphas])
                       for i, l in enumerate(L)}
pont = {l: dict(RMSE=float(np.sqrt(np.mean(R[:, i] ** 2))),
                R2=float(1 - np.sum(R[:, i] ** 2) / np.sum((Y[:, i] - Y[:, i].mean()) ** 2))) for i, l in enumerate(L)}
saida = {"n_validacao": n, "nominal": {"cob68": 68.27, "cob95": 95.45, "d2_mediana_chi2_4": float(chi2.ppf(0.5, 4)),
                                       "d2_media_chi2_4": 4.0},
         "acuracia_pontual_mu": pont, "modelos": res}
json.dump(saida, open(os.path.join(SAIDA, "calibracao.json"), "w", encoding="utf-8"), indent=2)
pd.DataFrame(res).T.to_csv(os.path.join(SAIDA, "tabela_calibracao.csv"))

nomes = {"nii_6584_ew": "[NII]", "halpha_ew": r"H$\alpha$", "oiii_5007_ew": "[OIII]", "hbeta_ew": r"H$\beta$"}
rot = {"completo": r"Full model, $\Sigma(\mathbf{X})$ (joint)", "diagonal": r"Diagonal $\Sigma(\mathbf{X})$ (joint)",
       "constante": r"Constant $\Sigma_0$ (joint)", "global_4D": "Global 4D normal (joint)"}
fig, ax = plt.subplots(figsize=(6.2, 5.6))
ax.plot([0, 1], [0, 1], color="gray", lw=1, ls=":", label="Perfect calibration")
for nome, c, lw in [("completo", "black", 2.2), ("diagonal", "tab:orange", 1.6), ("constante", "tab:blue", 1.6),
                    ("global_4D", "tab:gray", 1.4)]:
    ax.plot(alphas, curvas[nome], color=c, lw=lw, label=rot[nome])
for (l, cm), ls in zip(curvas_marg.items(), ["--", "-.", (0, (5, 1, 1, 1)), (0, (1, 1))]):
    ax.plot(alphas, cm, color="black", lw=1.0, ls=ls, label=f"Full model, {nomes[l]} (marginal)")
ax.set_xlabel("Nominal probability of the central region")
ax.set_ylabel("Fraction of validation galaxies inside")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(True, alpha=0.2)
ax.legend(fontsize=7.5, loc="upper left")
ax.set_title("Calibration on the validation set", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(PASTA, "fig_calibracao.png"), dpi=200); plt.close(fig)
pd.set_option("display.width", 220)
print(pd.DataFrame(res).T.round(3).to_string()); print(json.dumps(pont, indent=1)); print("FIM")
