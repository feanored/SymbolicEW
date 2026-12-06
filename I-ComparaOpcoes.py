"""
Compara lado a lado as opções analisadas por G-AnaliseEnxuta.py (versão enxuta).
Lê results/<opcao>/dados/resumo.json e gera:
  results/COMPARACAO_OPCOES.xlsx  (requer openpyxl)
  results/COMPARACAO_OPCOES.md
Uso: python I-ComparaOpcoes.py [opcao1 opcao2 ...]
"""
import os, sys, json
import pandas as pd

OPCOES = sys.argv[1:] or ["opcao1_modelos_atuais", "opcao2_100ger", "opcao3_cholesky_100ger"]
ROTULO = {"opcao1_modelos_atuais": "Opção 1: modelos atuais",
          "opcao2_100ger": "Opção 2: 100 gerações",
          "opcao3_cholesky_100ger": "Opção 3: Cholesky + 100 ger."}
BASE = "results"
LINHAS = ["nii", "ha", "oiii", "hb"]


EXPLICA_CHOLESKY = """## O que é a opção com Cholesky (opção 3)

É um jeito de garantir que a matriz de covariância Σ prevista pelo Operon seja sempre válida.

**O problema (opções 1 e 2).** Cada galáxia precisa de uma Σ 4×4, com as 4 variâncias e as 6 covariâncias das linhas.
Nas opções 1 e 2, cada um desses 10 números é previsto por uma equação separada, sem que nenhuma "saiba" das outras.
O conjunto resultante muitas vezes não forma uma matriz de covariância possível. Por exemplo, a correlação implícita
entre Hα e Hβ passa de 1 em 41% das galáxias, o que é matematicamente impossível. Sem correção não dá para sortear
amostras, então 59% das matrizes precisam ser "consertadas" à força antes da amostragem, zerando os autovalores
negativos. Os revisores criticaram exatamente isso (R1-10, R2-Q3.6).

**A solução (opção 3).** Toda matriz de covariância válida pode ser escrita como Σ = L Lᵀ, onde L é uma matriz
triangular inferior (zeros acima da diagonal) com a diagonal positiva. Essa é a decomposição de Cholesky. O caminho
também vale ao contrário: **qualquer** L desse tipo, multiplicada pela sua transposta, dá uma Σ válida.

Então, em vez de prever Σ, o Operon prevê os 10 elementos de L:

- os 4 da diagonal, na forma log L_ii, porque a exponencial garante que fiquem positivos;
- os 6 de baixo, L_ij, que podem ter qualquer valor.

Quaisquer que sejam os valores que as equações produzirem, Σ = L Lᵀ sai sempre válida. Com isso, nenhuma matriz
precisa de correção, nenhuma correlação passa de 1 e nada precisa ser consertado.

**Bônus.** A amostragem fica mais simples, porque amostra = μ + L·z, com z normal padrão.

**Custo.** Os 10 números de L são menos interpretáveis que "variância de Hα" ou "covariância Hα–Hβ". Para recuperar
esses valores é preciso multiplicar L Lᵀ. A técnica é padrão em estatística (Pinheiro & Bates 1996).
"""


def carregar(o):
    f = os.path.join(BASE, o, "dados", "resumo.json")
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None


def r2_val(o):
    """R² médio de validação (células LHS da validação) dos estimadores desta opção."""
    for f in ["tabela_estimadores.csv", "tabela_estimadores_cholesky.csv"]:
        pth = os.path.join(BASE, o, "dados", f)
        if os.path.exists(pth):
            t = pd.read_csv(pth)
            if "modelo" in t:
                t = t[t.modelo == ("antigo" if o.startswith("opcao1") else "novo")]
            return float(t["r2_lhc_val"].mean())
    return None


def tabela():
    res = {o: carregar(o) for o in OPCOES}
    rows = []

    def add(nome, fn):
        r = {"Item": nome}
        for o, d in res.items():
            try:
                r[o] = fn(d, o)
            except Exception:
                r[o] = "n/d"
        rows.append(r)

    pm = lambda d, k: f"{d['metricas'][k]['completo']['media']:.4f} ± {d['metricas'][k]['completo']['dp']:.4f}"
    add("Σ que precisaram de correção", lambda d, o: f"{d['sigma']['pct_corrigidas']:.1f}%")
    add("|ρ| > 1 em Hα–Hβ", lambda d, o: f"{d['sigma']['pct_rho_maior_que_1_ha_hb']:.1f}%")
    for k, nome in [("KS2D", "KS-2D"), ("KL", "D_KL"), ("E", "Energia"), ("W", "Wasserstein W1")]:
        add(f"{nome}: modelo", lambda d, o, k=k: pm(d, k))
        add(f"{nome}: z vs ruído", lambda d, o, k=k: f"{d['metricas'][k]['z']:.1f}")
    add("Permutação energia: rejeições (n=250 / 500 / 1000)",
        lambda d, o: " / ".join(f"{d['permutacoes'][f'energia_n{n}_p']['rejeicoes']}" for n in (250, 500, 1000)) + " de 10")
    add("Permutação Wasserstein: rejeições (n=250)", lambda d, o: f"{d['permutacoes']['wass_n250_p']['rejeicoes']} de 10")
    add("Marginais D_KS ([NII] / Hα / [OIII] / Hβ)", lambda d, o: " / ".join(f"{d['marginais'][l]['KS_D']:.3f}" for l in LINHAS))
    add("Marginais χ²/ν ([NII] / Hα / [OIII] / Hβ)", lambda d, o: " / ".join(f"{d['marginais'][l]['chi2_nu']:.1f}" for l in LINHAS))
    add("R² médio de validação dos estimadores (opção 3: alvos de Cholesky, não comparável)", lambda d, o: f"{r2_val(o):.3f}")
    d0 = next(d for d in res.values() if d)
    ruido = ", ".join(f"{n} {d0['metricas'][k]['nulo']['media']:.4f}" for k, n in
                      [("KS2D", "KS-2D"), ("KL", "D_KL"), ("E", "Energia"), ("W", "W1")])
    notas = ["z = quantos desvios-padrão do ruído o modelo fica acima dele (0 = indistinguível de dados reais). Menor é melhor em todas as linhas.",
             f"Ruído (metade A vs metade B da validação, igual para as 3 opções): {ruido}.",
             "Detalhes de cada opção: results/<opção>/RESUMO.md; texto para o artigo: results/<opção>/PARAGRAFOS_ARTIGO.md."]
    return pd.DataFrame(rows), notas


if __name__ == "__main__":
    df, notas = tabela()
    cab = [ROTULO.get(o, o) for o in OPCOES]
    md = ["# Comparação das opções", "", "| Item | " + " | ".join(cab) + " |", "|---|" + "---|" * len(OPCOES)]
    md += [f"| {r['Item']} | " + " | ".join(str(r[o]) for o in OPCOES) + " |" for _, r in df.iterrows()]
    md += [""] + [f"- {n}" for n in notas]
    md += ["", EXPLICA_CHOLESKY]
    open(os.path.join(BASE, "COMPARACAO_OPCOES.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        wb = Workbook(); ws = wb.active; ws.title = "Comparação"
        f = Font(name="Arial", size=15); fb = Font(name="Arial", size=15, bold=True)
        fh = Font(name="Arial", size=15, bold=True, color="FFFFFF"); fn = Font(name="Arial", size=13, italic=True)
        fill = PatternFill("solid", fgColor="1F4E78"); bd = Border(*(Side(style="thin", color="BFBFBF"),) * 4)
        for j, h in enumerate(["Item"] + cab, 1):
            c = ws.cell(row=1, column=j, value=h); c.font = fh; c.fill = fill; c.border = bd
            c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        for i, (_, r) in enumerate(df.iterrows(), 2):
            for j, h in enumerate(["Item"] + OPCOES, 1):
                c = ws.cell(row=i, column=j, value=r[h]); c.font = fb if j == 1 else f; c.border = bd
                c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="left" if j == 1 else "center")
        for k, n in enumerate(notas):
            ws.cell(row=len(df) + 3 + k, column=1, value=n).font = fn
        ws.column_dimensions["A"].width = 62
        for col in "BCD":
            ws.column_dimensions[col].width = 36
        ws.row_dimensions[1].height = 42
        ws.freeze_panes = "B2"
        wb.save(os.path.join(BASE, "COMPARACAO_OPCOES.xlsx"))
        print("xlsx ok")
    except ImportError:
        print("openpyxl ausente: só o .md foi gerado")
    print("\n".join(md))
