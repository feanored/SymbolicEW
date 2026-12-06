"""
Interpretação física dos elementos de Cholesky (opção 3), a partir das Σ das células LHS de treino.
Ordem das linhas: [NII], Hα, [OIII], Hβ (índices 1..4). Identidade usada:
    L_ij = Cov(i, j | 1..j-1) / DP(j | 1..j-1),   L_ii = DP(i | 1..i-1)
Calcula por célula as correlações parciais correspondentes e a fração da variância entre células
que é sinal (e não ruído amostral de k = 100 galáxias), via transformação de Fisher.
Uso (na raiz do SymbolicEW): python results/opcao3_cholesky_100ger/dados/interpretabilidade_cholesky.py
Saída: interpretabilidade_cholesky.csv (nesta pasta) + resumo impresso.
"""
import os, sys, json, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.getcwd(); sys.path.insert(0, RAIZ)
from metricas_plots import PlotsMetricas
spec = importlib.util.spec_from_file_location("hchol", os.path.join(RAIZ, "H-OperonCholesky.py"))
hchol = importlib.util.module_from_spec(spec); spec.loader.exec_module(hchol)

p = PlotsMetricas(); L = p.targets[:4]; NOME = ["[NII]", "Ha", "[OIII]", "Hb"]
lhc = pd.read_parquet(os.path.join(AQUI, "train_lhc_hoje.parquet"))
S = hchol.sigma_celulas(lhc, L)                       # (n, 4, 4), ddof = 1
k = int(lhc.cell_size.iloc[0])


def parcial(S, i, j, cond):
    """correlação parcial e covariância parcial de i, j dado cond, por célula."""
    a = [i, j]
    if cond:
        Saa, Sab, Sbb = S[:, a][:, :, a], S[:, a][:, :, cond], S[:, cond][:, :, cond]
        C = Saa - Sab @ np.linalg.solve(Sbb, np.transpose(Sab, (0, 2, 1)))
    else:
        C = S[:, a][:, :, a]
    return C[:, 0, 1] / np.sqrt(C[:, 0, 0] * C[:, 1, 1]), C


def confiab(r, ncond):
    """fração da variância entre células de atanh(r) que não é ruído amostral (SE² = 1/(k-3-ncond))."""
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)); v = z.var(ddof=1); ruido = 1 / (k - 3 - ncond)
    return max(0.0, 1 - ruido / v)


Lc = np.linalg.cholesky(S + 1e-12 * np.eye(4))
X = lhc[p.features]
linhas = []
for i in range(4):
    for j in range(i):
        cond = list(range(j))
        r, C = parcial(S, i, j, cond)
        Lij_ident = C[:, 0, 1] / np.sqrt(C[:, 1, 1])        # deve coincidir com L_ij
        rho_feat = {f: spearmanr(r, X[f]).statistic for f in p.features}
        top = max(rho_feat, key=lambda f: abs(rho_feat[f]))
        linhas.append(dict(
            elemento=f"L_{NOME[i]},{NOME[j]}", alvo=f"chol_{L[i]}_{L[j]}",
            significado=f"corr({NOME[i]}, {NOME[j]}" + (f" | {', '.join(NOME[c] for c in cond)})" if cond else ")"),
            rho_parcial_mediana=np.median(r), rho_parcial_p16=np.percentile(r, 16), rho_parcial_p84=np.percentile(r, 84),
            confiabilidade=confiab(r, len(cond)),
            max_dif_identidade=float(np.abs(Lij_ident - Lc[:, i, j]).max()),
            feature_mais_ligada=top, spearman_feature=rho_feat[top]))
tab = pd.DataFrame(linhas)

# correlações brutas, para comparação
bruta = {f"corr({NOME[i]}, {NOME[j]})": np.median(S[:, i, j] / np.sqrt(S[:, i, i] * S[:, j, j]))
         for i in range(4) for j in range(i)}

# Hα | [NII] é a razão Hα/[NII] (eixo x do BPT)?  corr(resíduo, log Hα - log [NII]) = sqrt(Var r / Var x)
var_r = S[:, 1, 1] - S[:, 1, 0] ** 2 / S[:, 0, 0]
var_x = S[:, 1, 1] + S[:, 0, 0] - 2 * S[:, 1, 0]
c_res_razao = np.sqrt(var_r / var_x)
# [OIII] com a razão log([NII]/Hα) dentro da célula
cov_o_x = S[:, 2, 0] - S[:, 2, 1]                        # Cov([OIII], [NII] - Hα)
c_oiii_bptx = cov_o_x / np.sqrt(S[:, 2, 2] * var_x)
r32, _ = parcial(S, 2, 1, [0])
extra = {
    "corr([NII], Ha) mediana": float(np.median(S[:, 1, 0] / np.sqrt(S[:, 0, 0] * S[:, 1, 1]))),
    "corr(Ha | [NII], log Ha/[NII]) mediana": float(np.median(c_res_razao)),
    "corr([OIII], log [NII]/Ha) mediana": float(np.median(c_oiii_bptx)),
    "Spearman entre células: rho([OIII],Ha|[NII]) vs corr([OIII], log [NII]/Ha)": float(spearmanr(r32, c_oiii_bptx).statistic),
    "corr(Hb, Ha | [NII]) mediana": float(np.median(parcial(S, 3, 1, [0])[0])),
    "fração de Var(Hb) não explicada por [NII], Ha, [OIII] (mediana)": float(np.median(Lc[:, 3, 3] ** 2 / S[:, 3, 3])),
    "L_Hb,[OIII]^2 / Var(Hb) (mediana)": float(np.median(Lc[:, 3, 2] ** 2 / S[:, 3, 3])),
    "|L_Hb,[OIII] L_[OIII],[OIII]| / |Cov(Hb,[OIII])| (mediana)": float(np.median(np.abs(Lc[:, 3, 2] * Lc[:, 2, 2]) / np.abs(S[:, 3, 2]))),
}
terc = pd.qcut(lhc["mass"], 3, labels=["baixa", "media", "alta"])
for t in ["baixa", "media", "alta"]:
    extra[f"corr([OIII], log [NII]/Ha) mediana, tercil de massa {t}"] = float(np.median(c_oiii_bptx[(terc == t).values]))
tab.to_csv(os.path.join(AQUI, "interpretabilidade_cholesky.csv"), index=False)
json.dump({"correlacoes_brutas_medianas": bruta, "extra": extra}, open(os.path.join(AQUI, "interpretabilidade_cholesky.json"), "w",
          encoding="utf-8"), indent=2, ensure_ascii=False)
pd.set_option("display.width", 250)
print(tab.drop(columns="alvo").round(3).to_string(index=False))
print("\ncorrelações brutas (medianas):", {a: round(b, 3) for a, b in bruta.items()})
for a, b in extra.items():
    print(f"{a}: {b:.3f}")
