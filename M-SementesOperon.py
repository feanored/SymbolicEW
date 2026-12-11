"""
Sensibilidade à semente evolutiva do Operon (revisor 2, Q3.10), para os 14 estimadores
da versão final (opção 3: 4 médias + 10 termos do fator de Cholesky).

O conjunto de treino LHS, a configuração do Operon e o conjunto de validação são os mesmos
da versão final; só muda o random_state do Operon. A semente 4321 é a dos modelos do artigo
(results/opcao3_cholesky_100ger/operon) e não é retreinada.

Etapa 1 (treino):  python M-SementesOperon.py
    Salva cada modelo em results/opcao3_cholesky_100ger/sementes/s<semente>/operon/<nome>.pkl
    assim que termina (nomes iguais aos do artigo, para o G-AnaliseEnxuta ler) e cada linha em
    sementes/dados/treino_sementes.csv. O que já existe é pulado; mostra ETA.
Etapa 2 (análise): python M-SementesOperon.py --analise
    R² de validação, complexidade e variáveis usadas por estimador e semente; métricas no plano
    BPT (mesmas N realizações e mesmos sorteios z para todas as sementes, de modo que só o
    modelo muda) e frações SF/Composta/AGN. Saídas em sementes/dados/ e sementes/RESUMO.md.
"""
import os, sys, time, json, pickle, re, importlib.util
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

OPCAO = "results/opcao3_cholesky_100ger"
BASE_DIR = os.path.join(OPCAO, "sementes")
DADOS = os.path.join(BASE_DIR, "dados")
SEMENTE_ARTIGO = 4321
SEMENTES_NOVAS = [1637, 8334, 7910, 3576]          # da lista já usada em D-BIC_Operon.py
N_JOBS, N_THREADS = 3, 4
CFG = {"population_size": 2000, "generations": 100, "max_evaluations": 10**9,
       "allowed_symbols": "add,sub,mul,aq,constant,variable,pow,exp,tanh", "max_length": 25,
       "max_depth": 100, "optimizer_iterations": 1000,
       "model_selection_criterion": "bayesian_information_criterion",
       "objectives": ["r2", "length"], "n_threads": N_THREADS}


def dados_treino():
    from sklearn.model_selection import train_test_split
    from metricas_plots import PlotsMetricas
    spec = importlib.util.spec_from_file_location("H", "H-OperonCholesky.py")
    H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
    p = PlotsMetricas(); L = p.targets[:4]
    lhc = pd.read_parquet(os.path.join(OPCAO, "dados", "train_lhc_hoje.parquet"))
    Yc = pd.read_parquet(os.path.join(OPCAO, "dados", "alvos_cholesky_treino.parquet"))
    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    _, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
    tlhc = p.lhs_subsample_with_stats(test, p.features, L, n=1000, k_neighbors=100, seed=7)
    Yct, _ = H.alvos_cholesky(tlhc, L)
    alvos, alvos_val = {}, {}
    for l in L:                                       # médias: arquivo <linha>_all_mean
        alvos[f"{l}_all_mean"] = lhc[f"{l}_mean"].values
        alvos_val[f"{l}_all_mean"] = tlhc[f"{l}_mean"].values
    for c in Yc.columns:                              # Cholesky: arquivo chol_*
        alvos[c] = Yc[c].values
        alvos_val[c] = Yct[c].values
    X = lhc[p.features].values.astype(np.float64)
    Xt = tlhc[p.features].values.astype(np.float64)
    return p, X, Xt, alvos, alvos_val


def treina(nome, semente, X, y, Xt, yt):
    sys.path.insert(0, os.getcwd())
    from sklearn.metrics import r2_score
    from metricas_plots import PlotsMetricas
    p = PlotsMetricas()
    t0 = time.perf_counter()
    m = p.treinar_operon({**CFG, "random_state": semente}, X, y.astype(np.float64))
    dt = time.perf_counter() - t0
    mdir = os.path.join(BASE_DIR, f"s{semente}", "operon")
    pickle.dump(m, open(os.path.join(mdir, f"{nome}.pkl"), "wb"))
    s = m.stats_
    return dict(semente=semente, estimador=nome, segundos=round(dt, 1), r2_treino=s["model_r2"],
                r2_val=r2_score(yt, m.predict(Xt)), bic=s["model_bic"], complexidade=s["model_complexity"],
                expressao=m.expression)


def etapa_treino():
    os.makedirs(DADOS, exist_ok=True)
    for s in SEMENTES_NOVAS:
        os.makedirs(os.path.join(BASE_DIR, f"s{s}", "operon"), exist_ok=True)
    json.dump({"operon": CFG, "sementes_novas": SEMENTES_NOVAS, "semente_artigo": SEMENTE_ARTIGO,
               "treino": f"{OPCAO}/dados/train_lhc_hoje.parquet (o mesmo LHS do artigo)",
               "obs": "só o random_state muda; n_threads = 4 com 3 treinos em paralelo"},
              open(os.path.join(DADOS, "config_sementes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    p, X, Xt, alvos, alvos_val = dados_treino()
    csv = os.path.join(DADOS, "treino_sementes.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    # tempo de referência (12 threads) por estimador, para ordenar e estimar o ETA
    ref = pd.read_csv(os.path.join(OPCAO, "dados", "tabela_estimadores_cholesky.csv")).set_index("estimador").segundos.to_dict()
    t2 = pd.read_csv("results/opcao2_100ger/dados/tabela_estimadores.csv")
    for _, r in t2[t2.modelo == "novo"].iterrows():
        if r.estimador.endswith("_mean"):
            ref[r.estimador.replace("_mean", "_all_mean")] = r.segundos
    tarefas = [(n, s) for s in SEMENTES_NOVAS for n in alvos
               if not os.path.exists(os.path.join(BASE_DIR, f"s{s}", "operon", f"{n}.pkl"))]
    tarefas.sort(key=lambda t: -ref.get(t[0], 300))
    W = sum(ref.get(n, 300) for n, _ in tarefas); feito = 0.0
    print(f"tarefas: {len(tarefas)} | {N_JOBS} em paralelo x {N_THREADS} threads | "
          f"referência sequencial (12 threads) {W/3600:.1f} h", flush=True)
    t0 = time.time()
    gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(treina)(n, s, X, alvos[n], Xt, alvos_val[n]) for n, s in tarefas)
    for k, r in enumerate(gen, 1):
        rows.append(r); pd.DataFrame(rows).to_csv(csv, index=False)
        feito += ref.get(r["estimador"], 300); el = time.time() - t0
        eta = el * (W - feito) / feito
        print(f"[{k}/{len(tarefas)}] s{r['semente']} {r['estimador']} {r['segundos']/60:.1f} min "
              f"R2_val={r['r2_val']:.3f} | decorrido {el/60:.0f} min | faltam ~{eta/60:.0f} min", flush=True)
    print("TREINO_OK", flush=True)


# --------------------------------------------------------------------------- etapa 2: análise
N_REAL = 50                     # realizações por semente (mesmas seeds de sorteio para todas)
VARS = ["atflux", "atmass", "aZflux", "aZmass", "mass", "Av"]          # X1..X6


def carrega(nome_arquivo, nome_mod):
    spec = importlib.util.spec_from_file_location(nome_mod, nome_arquivo)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def realiza(r, cfg, mu, A, V4):
    sys.path.insert(0, os.getcwd())
    G = carrega("G-AnaliseEnxuta.py", "G")
    return G.uma_realizacao(r, cfg, mu, A, V4)


def variaveis(expr):
    return sorted({int(k) for k in re.findall(r"X(\d)", expr)})


def etapa_analise():
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score
    from scipy.stats import spearmanr
    from metricas_plots import calcula_ocupacao_bpt
    G = carrega("G-AnaliseEnxuta.py", "G")
    cfg = dict(G.PADRAO); cfg.update(json.load(open(os.path.join(OPCAO, "dados", "config.json"), encoding="utf-8")))
    p, X_lhc, Xt_lhc, alvos, alvos_val = dados_treino()
    L = p.targets[:4]
    d = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
    _, test = train_test_split(d[p.features + L], test_size=0.25, random_state=4321)
    X = test[p.features].to_numpy(np.float64); V4 = test[L].to_numpy(np.float64)
    Cv = spearmanr(V4).correlation
    pares = [(i, j) for i in range(4) for j in range(i)]
    occ_v = calcula_ocupacao_bpt(V4[:, 0] - V4[:, 1], V4[:, 2] - V4[:, 3])

    pastas = {SEMENTE_ARTIGO: OPCAO, **{s: os.path.join(BASE_DIR, f"s{s}") for s in SEMENTES_NOVAS}}
    est_rows, real_rows = [], []
    rpath = os.path.join(DADOS, "realizacoes_sementes.csv")
    feitas = pd.read_csv(rpath) if os.path.exists(rpath) else pd.DataFrame(columns=["semente", "realizacao"])
    t0 = time.time()
    for k, (sem, pasta) in enumerate(pastas.items(), 1):
        mdir = os.path.join(pasta, "operon")
        for nome in alvos:
            m = pickle.load(open(os.path.join(mdir, f"{nome}.pkl"), "rb"))
            v = variaveis(m.expression)
            est_rows.append(dict(semente=sem, estimador=nome, r2_val=r2_score(alvos_val[nome], m.predict(Xt_lhc)),
                                 r2_treino=m.stats_["model_r2"], complexidade=m.stats_["model_complexity"],
                                 variaveis=" ".join(f"X{i}" for i in v), usa_Av=int(6 in v), expressao=m.expression))
        g = G.Gerador(pasta, cfg, p, X)
        ja = set(feitas.loc[feitas.semente == sem, "realizacao"])
        faltam = [r for r in range(N_REAL) if r not in ja]
        if faltam:
            rows = Parallel(n_jobs=cfg["n_jobs"])(delayed(realiza)(r, cfg, g.mu, g.A, V4) for r in faltam)
            extra = []
            for row in rows:
                s = g.amostrar(cfg["seed_base"] + row["realizacao"])
                Cs, Cs_res, Cvr = spearmanr(s).correlation, spearmanr(s - g.mu).correlation, spearmanr(V4 - g.mu).correlation
                row["Delta_glob"] = float(sum(abs(Cs[i, j] - Cv[i, j]) for i, j in pares))
                row["Delta_res"] = float(sum(abs(Cs_res[i, j] - Cvr[i, j]) for i, j in pares))
                row.update({f"occ_{c}": v for c, v in calcula_ocupacao_bpt(s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]).items()})
                row["semente"] = sem
                extra.append(row)
            feitas = pd.concat([feitas, pd.DataFrame(extra)], ignore_index=True)
            feitas.to_csv(rpath, index=False)
        el = time.time() - t0
        print(f"semente {sem}: {k}/{len(pastas)} | decorrido {el/60:.1f} min | faltam ~{el/k*(len(pastas)-k)/60:.1f} min", flush=True)

    E = pd.DataFrame(est_rows); E.to_csv(os.path.join(DADOS, "estimadores_sementes.csv"), index=False)
    R = feitas[feitas.realizacao < N_REAL]
    medias = [f"{l}_all_mean" for l in L]
    res = {"n_realizacoes": N_REAL, "validacao_ocupacao": occ_v, "sementes": {}}
    for sem in pastas:
        e = E[E.semente == sem]; r = R[R.semente == sem]
        res["sementes"][str(sem)] = dict(
            r2_val_medias=float(e[e.estimador.isin(medias)].r2_val.mean()),
            r2_val_cholesky=float(e[~e.estimador.isin(medias)].r2_val.mean()),
            complexidade_total=int(e.complexidade.sum()),
            medias_com_Av=int(e[e.estimador.isin(medias)].usa_Av.sum()),
            cholesky_com_Av=int(e[~e.estimador.isin(medias)].usa_Av.sum()),
            **{f"{k}_media": float(r[f"completo_{k}"].mean()) for k in ["E", "W", "KS2D", "KL"]},
            **{f"{k}_dp": float(r[f"completo_{k}"].std(ddof=1)) for k in ["E", "W", "KS2D", "KL"]},
            Delta_glob=float(r.Delta_glob.mean()), Delta_res=float(r.Delta_res.mean()),
            **{f"occ_{c}": float(r[f"occ_{c}"].mean()) for c in ["SF", "Composite", "AGN"]})
    S = pd.DataFrame(res["sementes"]).T
    res["entre_sementes"] = {c: dict(media=float(S[c].mean()), dp=float(S[c].std(ddof=1)), min=float(S[c].min()),
                                     max=float(S[c].max())) for c in S.columns}
    # variabilidade de Monte Carlo (dentro de semente) para comparar com a variabilidade entre sementes
    res["dp_monte_carlo_medio"] = {k: float(np.mean([res["sementes"][s][f"{k}_dp"] for s in res["sementes"]]))
                                   for k in ["E", "W", "KS2D", "KL"]}
    json.dump(res, open(os.path.join(DADOS, "resumo_sementes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    S.to_csv(os.path.join(DADOS, "resumo_por_semente.csv"))
    # presença de variáveis: fração de sementes em que cada X entra em cada estimador
    pres = E.assign(**{f"X{i}": E.variaveis.str.contains(f"X{i}\\b") for i in range(1, 7)}) \
            .groupby("estimador")[[f"X{i}" for i in range(1, 7)]].sum().astype(int)
    pres.to_csv(os.path.join(DADOS, "presenca_variaveis_sementes.csv"))
    print(S.round(4).to_string()); print(pres.to_string())
    print(json.dumps(res["entre_sementes"], indent=1)); print("ANALISE_OK", flush=True)


if __name__ == "__main__":
    if "--analise" in sys.argv:
        etapa_analise()
    else:
        etapa_treino()
