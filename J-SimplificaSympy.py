"""
J-SimplificaSympy.py: simplificação algébrica (SymPy) das 14 equações da versão final
(opção 3: 4 médias + 10 elementos do fator de Cholesky). Atende ao pedido R2-Q3.7.

NÃO retreina nada: lê os pickles salvos em results/opcao3_cholesky_100ger/operon/,
reconstrói cada árvore do Operon com precisão total (coeficientes float32 escritos
com 17 dígitos) e, para cada equação:
  1. converte para SymPy (a avaliação automática já junta constantes e distribui
     coeficientes numéricos, por exemplo o escalonamento linear C1 + C2 f(X));
  2. tenta sympy.simplify e sympy.factor_terms (com tempo limite por equação);
  3. escolhe a forma com menos nós entre as que passam no teste numérico;
  4. teste numérico: compara a forma escolhida com a expressão original, ambas em
     float64, nos 31 455 objetos do conjunto de validação (mesmo split do artigo,
     seed 4321); a diferença entre a original em float64 e o model.predict do
     Operon (float32) é informada à parte;
  5. recontagem de nós e de constantes, antes e depois;
  6. casos-limite: constantes grandes, tanh saturada, faixa dos argumentos de
     exp e das bases e expoentes de pow no conjunto de validação;
  7. LaTeX com as constantes trocadas por C_1, C_2, ... (numeração por equação,
     na ordem de aparição), para as tabelas do artigo.

Saídas em results/opcao3_cholesky_100ger/dados/simplificacao/:
  simplificacao.csv   uma linha por equação (nós, constantes, diferença numérica)
  simplificacao.json  tudo: expressões original/simplificada, constantes, checagens
  equacoes.tex        equações simplificadas (C_k) + valores das constantes
  RESUMO.md           resumo curto

Uso (na raiz do SymbolicEW, com o venv):
  python J-SimplificaSympy.py            # reaproveita o que já foi feito
  python J-SimplificaSympy.py --force    # refaz tudo
"""
import os, sys, json, time, pickle, multiprocessing as mp
import numpy as np
import pandas as pd
import sympy as sp
from sklearn.model_selection import train_test_split

PASTA = os.path.join("results", "opcao3_cholesky_100ger")
SAIDA = os.path.join(PASTA, "dados", "simplificacao")
TIMEOUT = 300           # segundos por equação para sympy.simplify
N_PROC = 6              # equações simplificadas em paralelo
TOL_REL = 1e-8          # |simplificada - original| máx. / DP da saída, ambas em float64

LINHAS = ["nii_6584_ew", "halpha_ew", "oiii_5007_ew", "hbeta_ew"]
ROTULO = {"nii_6584_ew": "[NII]", "halpha_ew": "Halpha", "oiii_5007_ew": "[OIII]", "hbeta_ew": "Hbeta"}
X = sp.symbols("X1:7")
LOCAIS = {f"X{i + 1}": X[i] for i in range(6)}
LOCAIS.update(sqrt=sp.sqrt, exp=sp.exp, tanh=sp.tanh, log=sp.log)


def estimadores():
    """(nome do arquivo, rótulo legível) na ordem das tabelas do artigo."""
    out = [(f"{l}_all_mean", f"mu {ROTULO[l]}") for l in LINHAS]
    out += [(f"chol_log_{l}", f"log L {ROTULO[l]}") for l in LINHAS]
    for i in range(4):
        for j in range(i):
            out.append((f"chol_{LINHAS[i]}_{LINHAS[j]}", f"L {ROTULO[LINHAS[i]]},{ROTULO[LINHAS[j]]}"))
    return out


# --------------------------------------------------------------------------- contagens
def nos(e):
    """Nós de uma árvore binária equivalente: Add/Mul com k argumentos contam k-1 operadores."""
    if e.is_Atom:
        return 1
    if isinstance(e, (sp.Add, sp.Mul)):
        return len(e.args) - 1 + sum(nos(a) for a in e.args)
    return 1 + sum(nos(a) for a in e.args)


def floats(e):
    """Constantes numéricas ajustadas (Float), com repetição, em pré-ordem."""
    return [a for a in sp.preorder_traversal(e) if isinstance(a, sp.Float)]


# --------------------------------------------------------------------------- Operon -> SymPy
def string_operon(m):
    import pyoperon.pyoperon as op
    ds = op.Dataset(np.asfortranarray(np.random.rand(3, 7)))
    var = {v.Hash: v.Name for v in sorted(ds.Variables, key=lambda v: v.Index)}
    return op.InfixFormatter.Format(m._rebuild_model(), var, 17).replace("^", "**")


def parse(s, avaliar):
    from sympy.parsing.sympy_parser import parse_expr
    return parse_expr(s, local_dict=LOCAIS, evaluate=avaliar)


def _trabalho(s, fila):
    """Processo filho: devolve as formas candidatas (srepr) de uma equação."""
    e = parse(s, True)
    cand = {"auto": e}
    try:
        cand["factor_terms"] = sp.factor_terms(e)
    except Exception:
        pass
    try:
        cand["simplify"] = sp.simplify(e)
    except Exception:
        pass
    fila.put({k: sp.srepr(v) for k, v in cand.items()})


# --------------------------------------------------------------------------- checagens
def avaliar(e, Xv):
    f = sp.lambdify(X, e, modules="numpy")
    with np.errstate(all="ignore"):
        y = f(*[Xv[:, i] for i in range(6)])
    return np.broadcast_to(np.asarray(y, dtype=np.float64), (len(Xv),))


def diferenca(y_ref, y):
    nan_ref, nan = ~np.isfinite(y_ref), ~np.isfinite(y)
    ok = ~nan_ref & ~nan
    d = np.abs(y_ref[ok] - y[ok])
    return dict(max_abs=float(d.max()) if d.size else 0.0,
                max_rel_dp=float(d.max() / np.std(y_ref[ok])) if d.size else 0.0,
                nan_ref=int(nan_ref.sum()), nan_novo=int(nan.sum()),
                nan_diferentes=int((nan_ref != nan).sum()))


def casos_limite(e, Xv):
    out = []
    for sub in sp.preorder_traversal(e):
        if isinstance(sub, sp.tanh):
            a = avaliar(sub.args[0], Xv)
            out.append(dict(tipo="tanh", arg=str(sub.args[0])[:120],
                            arg_min=float(np.nanmin(a)), arg_max=float(np.nanmax(a)),
                            frac_saturada=float(np.mean(np.abs(a) > 3))))
        elif isinstance(sub, sp.exp):
            a = avaliar(sub.args[0], Xv)
            out.append(dict(tipo="exp", arg=str(sub.args[0])[:120],
                            arg_min=float(np.nanmin(a)), arg_max=float(np.nanmax(a))))
        elif isinstance(sub, sp.Pow) and not sub.exp.is_Number:
            b, x = avaliar(sub.base, Xv), avaliar(sub.exp, Xv)
            out.append(dict(tipo="pow", base=str(sub.base)[:80], expoente=str(sub.exp)[:80],
                            base_min=float(np.nanmin(b)), base_max=float(np.nanmax(b)),
                            exp_min=float(np.nanmin(x)), exp_max=float(np.nanmax(x)),
                            frac_base_negativa=float(np.mean(b < 0))))
    grandes = sorted({float(c) for c in floats(e) if abs(float(c)) > 100}, key=abs, reverse=True)
    return dict(funcoes=out, constantes_grandes=grandes)


def reempacotar(e):
    """Desfaz a expansão (c X)^p -> c^p X^p que o SymPy faz automaticamente quando c^p
    fica enorme ou minúsculo (ex.: 1,7e43 / X1^44,6): volta a escrever (c' X)^p, com
    c' = K^(1/p), sem avaliar. Matematicamente idêntico; só legibilidade."""
    if e.is_Atom:
        return e
    args = [reempacotar(a) for a in e.args]
    if isinstance(e, sp.Mul):
        K = [a for a in args if isinstance(a, sp.Float)]
        P = [a for a in args if isinstance(a, sp.Pow) and a.base.is_Symbol and isinstance(a.exp, sp.Float)]
        if len(K) == 1 and P and abs(np.log10(abs(float(K[0])))) > 2:
            k, pw = K[0], max(P, key=lambda a: abs(float(a.exp)))
            sinal = -1 if k < 0 else 1
            c = sp.Float(abs(float(k)) ** (1.0 / float(pw.exp)), 17)
            novo = sp.Pow(sp.Mul(c, pw.base, evaluate=False), pw.exp, evaluate=False)
            resto = [a for a in args if a is not k and a is not pw]
            fatores = ([sp.Integer(-1)] if sinal < 0 else []) + resto + [novo]
            return sp.Mul(*fatores, evaluate=False)
    return e.func(*args, evaluate=False) if isinstance(e, (sp.Add, sp.Mul, sp.Pow)) else e.func(*args)


def latex_ck(e, k0):
    """Troca as constantes por C_k (k a partir de k0) e devolve (latex, lista de valores).
    Uma constante que reaparece com o sinal trocado (ex.: o fator de escala distribuído
    pelo SymPy em dois termos) vira -C_k, sem criar constante nova."""
    import re
    vals, mapa, por_abs = [], {}, {}
    for c in floats(e):
        if c in mapa:
            continue
        if abs(float(c)) in por_abs:
            s, sinal = por_abs[abs(float(c))]
            mapa[c] = s if float(c) == vals[int(s.name[4:7])] else -s
            continue
        # nome provisório que o LaTeX do SymPy imprime literalmente e que vem antes de X
        mapa[c] = sp.Symbol("C_{q%03d}" % len(vals))
        por_abs[abs(float(c))] = (mapa[c], 1)
        vals.append(float(c))
    lt = sp.latex(e.xreplace(mapa))
    ordem = list(dict.fromkeys(int(i) for i in re.findall(r"C_\{q(\d+)\}", lt)))  # ordem de aparição
    novo = {old: k0 + n for n, old in enumerate(ordem)}
    lt = re.sub(r"C_\{q(\d+)\}", lambda m: f"C_{{{novo[int(m.group(1))]}}}", lt)
    return lt, [vals[old] for old in ordem]


# --------------------------------------------------------------------------- principal
def main():
    force = "--force" in sys.argv
    os.makedirs(SAIDA, exist_ok=True)
    jpath = os.path.join(SAIDA, "simplificacao.json")
    feito = {} if force or not os.path.exists(jpath) else json.load(open(jpath, encoding="utf-8"))

    sys.path.insert(0, ".")
    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    feats = ["atflux", "atmass", "aZflux", "aZmass", "mass", "Av"]
    _, val = train_test_split(d[feats + LINHAS], test_size=0.25, random_state=4321)
    Xv = val[feats].to_numpy(np.float64)
    print(f"Validação: {len(Xv)} objetos; X1..X6 = {feats}", flush=True)

    lista = estimadores()
    modelos, strings = {}, {}
    for arq, _ in lista:
        m = pickle.load(open(os.path.join(PASTA, "operon", arq + ".pkl"), "rb"))
        modelos[arq], strings[arq] = m, string_operon(m)

    # simplificação em paralelo, com tempo limite e contador regressivo
    pend = [a for a, _ in lista if a not in feito]
    cand, ativos, t0, prontos = {}, {}, time.time(), 0
    while pend or ativos:
        while pend and len(ativos) < N_PROC:
            a = pend.pop(0); q = mp.Queue()
            p = mp.Process(target=_trabalho, args=(strings[a], q)); p.start()
            ativos[a] = (p, q, time.time())
        time.sleep(0.5)
        for a in list(ativos):
            p, q, ti = ativos[a]
            res = None
            if not q.empty():
                res = q.get()
            elif not p.is_alive() or time.time() - ti > TIMEOUT:
                try:
                    res = q.get(timeout=2)
                except Exception:
                    res = {}
            if res is None:
                continue
            if p.is_alive():
                p.terminate()
            p.join()
            if "simplify" not in res:
                print(f"  {a}: sympy.simplify excedeu {TIMEOUT} s ou falhou; usando as outras formas", flush=True)
            cand[a] = res or {"auto": sp.srepr(parse(strings[a], True))}
            del ativos[a]; prontos += 1
            dt = time.time() - t0
            eta = dt / prontos * (len(pend) + len(ativos))
            print(f"[{prontos}/{prontos + len(pend) + len(ativos)}] {a} pronto "
                  f"({dt:.0f} s; faltam ~{eta:.0f} s)", flush=True)

    linhas_csv, tex = [], []
    for arq, rot in lista:
        m, s = modelos[arq], strings[arq]
        if arq in feito:
            r = feito[arq]
        else:
            e0 = parse(s, False)
            y_ref = np.asarray(m.predict(Xv), dtype=np.float64)
            y0 = avaliar(parse(s, True), Xv)
            escolhas = []
            for nome, rep in cand[arq].items():
                e = reempacotar(eval(rep, sp.__dict__.copy()))      # srepr -> expressão
                dif = diferenca(y0, avaliar(e, Xv))
                ok = dif["max_rel_dp"] < TOL_REL and dif["nan_diferentes"] == 0
                escolhas.append((not ok, nos(e), len(floats(e)), nome, e, dif))
            escolhas.sort(key=lambda t: (t[0], t[1], t[2]))
            _, n1, c1, nome, e1, dif = escolhas[0]
            r = dict(rotulo=rot, complexidade_operon=int(m.stats_["model_complexity"]),
                     comprimento_operon=int(m.stats_["model_length"]),
                     nos_antes=nos(e0), nos_depois=n1,
                     constantes_antes=len(floats(e0)), constantes_depois=c1,
                     metodo=nome, diferenca=dif,
                     diferenca_float32=diferenca(y_ref, y0),
                     candidatos={t[3]: dict(nos=t[1], constantes=t[2], passou=not t[0]) for t in escolhas},
                     original=s, simplificada=str(e1), srepr=sp.srepr(e1),
                     limites=casos_limite(e1, Xv))
            feito[arq] = r
            json.dump(feito, open(jpath, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        e1 = reempacotar(eval(r["srepr"], sp.__dict__.copy()))
        lt, vals = latex_ck(e1, 1)          # numeração C_1, C_2, ... por equação
        r["latex_ck"], r["constantes_ck"] = lt, {f"C{1 + i}": v for i, v in enumerate(vals)}
        tex.append(f"% {rot} ({arq})\n{lt}\n% " + ", ".join(f"{k}={v:.6g}" for k, v in r["constantes_ck"].items()))
        linhas_csv.append(dict(estimador=arq, rotulo=rot, complexidade_operon=r["complexidade_operon"],
                               nos_antes=r["nos_antes"], nos_depois=r["nos_depois"],
                               constantes_antes=r["constantes_antes"], constantes_depois=r["constantes_depois"],
                               metodo=r["metodo"], max_abs_dif=r["diferenca"]["max_abs"],
                               max_dif_rel_dp=r["diferenca"]["max_rel_dp"],
                               max_dif_float32_rel_dp=r["diferenca_float32"]["max_rel_dp"],
                               constantes_distintas_ck=len(vals),
                               nan_validacao=r["diferenca"]["nan_ref"],
                               constantes_grandes=len(r["limites"]["constantes_grandes"]),
                               tanh_saturadas=sum(1 for f in r["limites"]["funcoes"]
                                                  if f["tipo"] == "tanh" and f["frac_saturada"] > 0.99)))
    json.dump(feito, open(jpath, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    tab = pd.DataFrame(linhas_csv)
    tab.to_csv(os.path.join(SAIDA, "simplificacao.csv"), index=False)
    open(os.path.join(SAIDA, "equacoes.tex"), "w", encoding="utf-8").write("\n\n".join(tex) + "\n")

    tot = tab[["nos_antes", "nos_depois", "constantes_antes", "constantes_depois", "complexidade_operon"]].sum()
    md = ["# Simplificação SymPy das 14 equações (opção 3)", "",
          f"- Nós (contagem SymPy, binária): {tot.nos_antes} antes, {tot.nos_depois} depois.",
          f"- Constantes: {tot.constantes_antes} antes, {tot.constantes_depois} depois.",
          f"- Complexidade Operon somada (artigo): {tot.complexidade_operon}.",
          f"- Constantes distintas nas tabelas (C_k; repetidas com sinal trocado viram -C_k): {int(tab.constantes_distintas_ck.sum())}.",
          f"- Maior diferença simplificada vs original (float64, validação, relativa ao DP da saída): "
          f"{tab.max_dif_rel_dp.max():.1e}.",
          f"- Maior diferença original float64 vs predict do Operon (float32): "
          f"{tab.max_dif_float32_rel_dp.max():.1e} (arredondamento float32, amplificado por pow com expoentes grandes).",
          f"- Equações com constantes |C| > 100: {int((tab.constantes_grandes > 0).sum())}; "
          f"tanh saturadas em > 99% da validação: {int(tab.tanh_saturadas.sum())}.", "",
          "| equação | nós antes | nós depois | const. antes | const. depois | método | dif. máx./DP |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {r.rotulo} | {r.nos_antes} | {r.nos_depois} | {r.constantes_antes} | {r.constantes_depois} "
           f"| {r.metodo} | {r.max_dif_rel_dp:.1e} |" for r in tab.itertuples()]
    dig = tabelas_artigo(feito, Xv)
    md += ["", f"Tabelas do artigo: tabelas_artigo.tex. Algarismos significativos das constantes por equação "
               f"(menor número com diferença < {TOL_TAB:g} DP): {dig}"]
    open(os.path.join(SAIDA, "RESUMO.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:9]))
    print(md[-1])
    print(f"Saídas em {SAIDA}")


# --------------------------------------------------------------------------- tabelas do artigo
TOL_TAB = 1e-4          # diferença máx. / DP aceita ao arredondar as constantes impressas
ROT_TEX = {"nii_6584_ew": r"[\mathrm{NII}]", "halpha_ew": r"\mathrm{H}\alpha",
           "oiii_5007_ew": r"[\mathrm{OIII}]", "hbeta_ew": r"\mathrm{H}\beta"}
COL_TEX = {"nii_6584_ew": r"[NII]$\lambda6584$", "halpha_ew": r"H$\alpha$",
           "oiii_5007_ew": r"[OIII]$\lambda5007$", "hbeta_ew": r"H$\beta$"}


def fmt(v, d):
    """d algarismos significativos em notação posicional (sem expoente)."""
    return np.format_float_positional(v, precision=d, unique=False, fractional=False, trim="-")


def tabelas_artigo(feito, Xv):
    grupos = [
        ("means", "Mean", [f"{l}_all_mean" for l in LINHAS],
         [COL_TEX[l] for l in LINHAS], [COL_TEX[l] for l in LINHAS],
         r"conditional means, $Y = \mu_i(\mathbf{X})$, of $\log_{10}(\mathrm{EW}_i/\text{\AA})$"),
        ("chol_diag", r"$\log L_{ii}$", [f"chol_log_{l}" for l in LINHAS],
         [f"$\\log L_{{{ROT_TEX[l]}}}$" for l in LINHAS], [COL_TEX[l] for l in LINHAS],
         r"logarithms of the diagonal elements of the Cholesky factor, $Y = \log L_{ii}(\mathbf{X})$"),
        ("chol_off", r"$L_{ij}$", [], [], [],
         r"off-diagonal elements of the Cholesky factor, $Y = L_{ij}(\mathbf{X})$"),
    ]
    for i in range(4):
        for j in range(i):
            a, b = LINHAS[i], LINHAS[j]
            grupos[2][2].append(f"chol_{a}_{b}")
            grupos[2][3].append(f"$L_{{{ROT_TEX[a]},{ROT_TEX[b]}}}$")
            grupos[2][4].append(COL_TEX[a].replace("$\\lambda6584$", "").replace("$\\lambda5007$", "")
                                + r"$\,\times\,$" + COL_TEX[b].replace("$\\lambda6584$", "").replace("$\\lambda5007$", ""))
    digitos, out = {}, []
    for chave, cab, arqs, rots, cols, desc in grupos:
        linhas_eq, consts = [], []
        for arq, rot in zip(arqs, rots):
            r = feito[arq]
            e = reempacotar(eval(r["srepr"], sp.__dict__.copy()))
            y = avaliar(e, Xv)
            dp = np.nanstd(y)
            for d in range(5, 10):                       # menor nº de algarismos que reproduz a equação
                er = e.xreplace({c: sp.Float(fmt(float(c), d), 17) for c in floats(e)})
                if np.nanmax(np.abs(avaliar(er, Xv) - y)) / dp < TOL_TAB:
                    break
            digitos[r["rotulo"]] = d
            lt, vals = latex_ck(e, 1)
            linhas_eq.append(f"{rot}\n & $\\displaystyle Y = {lt}$ \\\\")
            consts.append(vals)
        dt = max(digitos[feito[a]["rotulo"]] for a in arqs)   # mesmo nº de algarismos na tabela toda
        consts = [[fmt(v, dt) for v in vals] for vals in consts]
        out.append(
            f"\\begin{{table*}}[width=2\\columnwidth,cols=2,pos=t]\n"
            f"\\caption{{Simplified Operon equations for the {desc}, as functions of the six STARLIGHT "
            f"parameters $X_{{1}}$--$X_{{6}}$ (Table~\\ref{{tab:features}}). The constants $C_{{j}}$ are "
            f"listed in Table~\\ref{{tbl:cts_{chave}}}.}}\n"
            f"\\label{{tbl:eqs_{chave}}}\n"
            f"\\begin{{tabular*}}{{\\tblwidth}}{{@{{}} L L@{{}} }}\n\\toprule\n"
            f"Estimator & Equation \\\\\n\\midrule\n"
            + "\n\\midrule\n".join(linhas_eq) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table*}\n")
        n = max(len(c) for c in consts)
        corpo = []
        for k in range(n):
            corpo.append(f"$C_{{{k + 1}}}$ & " + " & ".join(c[k] if k < len(c) else "--" for c in consts) + " \\\\")
        larga = len(cols) > 4
        out.append(
            f"\\begin{{table{'*' if larga else ''}}}[p]\n\\centering "
            + ("\\small\n" if larga else "\\footnotesize\\setlength{\\tabcolsep}{1.5pt}\n")
            + f"\\caption{{Constants $C_{{j}}$ of the equations in Table~\\ref{{tbl:eqs_{chave}}} "
            f"(the {desc}).}}\n\\label{{tbl:cts_{chave}}}\n"
            f"\\begin{{tabular}}{{c{'r' * len(cols)}}}\n\\toprule\n"
            f"$C_{{j}}$ & " + " & ".join(cols) + " \\\\\n\\midrule\n"
            + "\n".join(corpo) + f"\n\\bottomrule\n\\end{{tabular}}\n\\end{{table{'*' if larga else ''}}}\n")
    open(os.path.join(SAIDA, "tabelas_artigo.tex"), "w", encoding="utf-8").write("\n".join(out))
    return digitos


if __name__ == "__main__":
    main()
