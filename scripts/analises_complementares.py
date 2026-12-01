#!/usr/bin/env python3
"""Análises complementares do Cap. 4 e do Apêndice C, com o motor de 18 regras.

Uso, a partir da raiz deste repositório (depois de rodar fuzzy_geotech/run_comparison.py
e scripts/bootstrap_ic.py)::

    python3 scripts/analises_complementares.py

Lê os resultados de ``run_comparison.py`` e grava em ``<results>/analises/``:

- ``lote_t08_resumo.csv``      médias, desvios, classes, regras por amostra;
- ``tabela6_linhas.csv``       linhas da Tabela 6 e as duas triplas do fim da 4.3;
- ``ic_rho_por_imagem.csv``    IC de rho(D, R) no Cenário 2, reamostrando por imagem;
- ``friedman.csv`` e ``ranks_medios.csv``  Friedman e Nemenyi (k = 8, N = 3);
- ``defuzzificacao.csv``       centroide, bisector e MOM nos 3 cenários;
- ``canonico_configs.csv``     exemplo canônico nas 8 configurações (T01 e T02 em destaque);
- ``matriz_R_UD.csv``          R(U, D), passo 0,01, I = 0 e I = 1;
- ``trindade88_resultados.csv`` e ``trindade88_resumo.csv``;
- ``cnn_metricas.csv``         acurácia, precisão, revocação, F1, AUC, matriz, ECE;
- ``cruzamentos_risco.csv``    cruzamentos das MFs do risco;
- ``valores_k.json``           todos os números acima, para scripts/gerar_valores_canonicos.py.

Semente 42 em todo sorteio. Reamostragem bootstrap: n = 1000, IC percentil.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
MOTOR = RAIZ / "fuzzy_geotech"
sys.path.insert(0, str(MOTOR))

import skfuzzy as fuzz  # noqa: E402
from skfuzzy import control as ctrl  # noqa: E402
from fuzzy_geotech import FuzzyGeotech, RISCO_MF_PARAMS_T08  # noqa: E402
from run_comparison import MF_CONFIGS, compute_metrics  # noqa: E402

logging.disable(logging.WARNING)


def pasta_resultados() -> Path:
    """results/ ao lado do motor; se não existir, a do repositório TCC/fuzzy_geotech."""
    for cand in (MOTOR / "results", RAIZ.parent / "TCC" / "fuzzy_geotech" / "results"):
        if (cand / "T08_tri_u_trap_d_risco").is_dir():
            return cand
    raise SystemExit("Pasta results/ não encontrada. Rode fuzzy_geotech/run_comparison.py antes.")


RES = pasta_resultados()
SAIDA = RES / "analises"
SAIDA.mkdir(exist_ok=True)
T08 = "T08_tri_u_trap_d_risco"
CENARIOS = ("Scen1", "Scen2", "Scen3")
SEMENTE = 42
N_BOOT = 1000
CORTES = (0.225, 0.525, 0.775)
CLASSES = ("baixo", "moderado", "alto", "critico")
CNN_CSV = MOTOR / "cnn_test_predictions.csv"
TRINDADE_CSV = RAIZ / "dados_terceiros" / "leituras_trindade_88.csv"

V: dict = {}


def classe(r):
    return np.array(CLASSES)[np.digitize(r, CORTES)]


def motor(shape: dict | None = None) -> FuzzyGeotech:
    fg = FuzzyGeotech()
    if shape is None:
        fg.load_t08_config()
    else:
        fg.load_membership_functions(shape)
    fg.build_system()
    return fg


def shape_de(cfg: str) -> dict:
    c = MF_CONFIGS[cfg]
    return {k: c[k] for k in ("umidade", "inclinacao", "dano", "risco")}


def ler(cfg: str, cen: str) -> pd.DataFrame:
    return pd.read_csv(RES / cfg / f"{cen}_results.csv")


# ---------------------------------------------------------------- tarefa 5
def lote_t08() -> None:
    linhas = []
    todos = []
    for cen in CENARIOS:
        df = ler(T08, cen)
        todos.append(df)
        linhas.append(resumo_lote(df, cen))
    linhas.append(resumo_lote(pd.concat(todos, ignore_index=True), "Todos"))
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDA / "lote_t08_resumo.csv", index=False)
    V["lote_t08"] = out.to_dict(orient="records")


def resumo_lote(df: pd.DataFrame, nome: str) -> dict:
    r = df["risco_crisp"].to_numpy()
    n_reg = df["n_regras_ativadas"].to_numpy()
    cl = classe(r)
    d = {
        "cenario": nome, "n": len(df),
        "R_media": r.mean(), "R_dp_pop": r.std(ddof=0), "R_dp_amostral": r.std(ddof=1),
        "R_min": r.min(), "R_max": r.max(),
        "regras_media": n_reg.mean(), "regras_max": int(n_reg.max()), "regras_min": int(n_reg.min()),
        "sem_regra": int((n_reg == 0).sum()), "fallback": int(df["fallback_usado"].sum()),
        "R_zero": int((r == 0).sum()),
    }
    for c in CLASSES:
        d[f"n_{c}"] = int((cl == c).sum())
        d[f"pct_{c}"] = 100 * (cl == c).mean()
    # coerência da coluna risco_classe do motor com os cortes
    d["classe_coerente"] = bool((df["risco_classe"].to_numpy() == cl).all())
    return d


def tabela6() -> None:
    pedidos = [
        ("A", "Scen1", 16), ("A", "Scen3", 16), ("B", "Scen1", 9), ("B", "Scen2", 9),
        ("C", "Scen2", 85), ("C", "Scen2", 174),
        ("tripla fim 4.3", "Scen2", 38), ("tripla fim 4.3", "Scen3", 103),
    ]
    linhas = []
    for par, cen, i in pedidos:
        row = ler(T08, cen).iloc[i]
        forcas = json.loads(row["rule_firing_strengths"])
        regras = "; ".join(f"{k} ({v:.2f})" for k, v in sorted(forcas.items(), key=lambda x: (-x[1], x[0])))
        linhas.append({
            "par": par, "cenario": cen, "linha": i, "U": row["umidade"], "I": int(row["inclinacao"]),
            "D": row["dano"], "regras": regras, "R": row["risco_crisp"], "classe": row["risco_classe"],
        })
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDA / "tabela6_linhas.csv", index=False)
    V["tabela6"] = out.to_dict(orient="records")


# ---------------------------------------------------------------- tarefa 6
def ic_por_imagem() -> None:
    """IC de rho(D, R) no Cenário 2 (T08) reamostrando imagens, não linhas."""
    p = pd.read_csv(CNN_CSV)["p_damage"].clip(0, 1).to_numpy()
    idx = np.random.default_rng(SEMENTE).choice(len(p), size=288, replace=True)  # = auto_align
    df = ler(T08, "Scen2")
    assert np.array_equal(df["dano"].to_numpy(), p[idx]), "pareamento das imagens não reproduzido"
    dano, risco = df["dano"].to_numpy(), df["risco_crisp"].to_numpy()
    grupos = {img: np.where(idx == img)[0] for img in np.unique(idx)}
    pontual = stats.spearmanr(dano, risco).statistic
    linhas = []
    for nome, universo in (("79 imagens sorteadas", np.array(sorted(grupos))), ("85 imagens", np.arange(len(p)))):
        rng = np.random.default_rng(SEMENTE)
        reps = []
        for _ in range(N_BOOT):
            escolha = rng.choice(universo, size=len(universo), replace=True)
            sel = np.concatenate([grupos.get(int(img), np.array([], dtype=int)) for img in escolha])
            reps.append(stats.spearmanr(dano[sel], risco[sel]).statistic)
        reps = np.array(reps)
        linhas.append({"reamostragem": f"por imagem ({nome})", "pontual": pontual, "media": reps.mean(),
                       "ic_inf": np.percentile(reps, 2.5), "ic_sup": np.percentile(reps, 97.5),
                       "n_unidades": len(universo)})
    ic = pd.read_csv(RES / "IC95_T08.csv")
    lin = ic[(ic.cenario == "Scen2") & (ic.metrica == "rho")].iloc[0]
    linhas.insert(0, {"reamostragem": "por linha (288)", "pontual": lin.pontual, "media": lin.media_bootstrap,
                      "ic_inf": lin.ic95_inf, "ic_sup": lin.ic95_sup, "n_unidades": 288})
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDA / "ic_rho_por_imagem.csv", index=False)
    V["ic_rho_cen2"] = out.to_dict(orient="records")
    V["imagens_sorteadas_distintas"] = int(len(grupos))
    V["ic95_t08"] = ic.to_dict(orient="records")


def friedman() -> None:
    summ = pd.read_csv(RES / "comparison_summary.csv")
    cfgs = list(MF_CONFIGS)
    metr = {"rho": "spearman_dano_risco_rho", "H_norm": "shannon_norm_entropy", "amplitude": "risco_amplitude"}
    k, n, q = len(cfgs), len(CENARIOS), 3.031
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    linhas, ranks_out = [], []
    for nome, col in metr.items():
        tab = summ.pivot(index="cenario", columns="config", values=col).loc[list(CENARIOS), cfgs]
        chi2, pval = stats.friedmanchisquare(*[tab[c].to_numpy() for c in cfgs])
        rk = tab.rank(axis=1, ascending=False, method="average")  # 1 = maior valor
        media = rk.mean(axis=0)
        linhas.append({"metrica": nome, "chi2": chi2, "p": pval, "k": k, "N": n, "q_0_05": q, "CD": cd,
                       "melhor": media.idxmin(), "rank_melhor": media.min(),
                       "T08_rank": media[T08], "maior_diferenca_ranks": media.max() - media.min()})
        for c in cfgs:
            ranks_out.append({"metrica": nome, "config": c, "rank_medio": media[c],
                              **{f"valor_{s}": tab.loc[s, c] for s in CENARIOS}})
    pd.DataFrame(linhas).to_csv(SAIDA / "friedman.csv", index=False)
    pd.DataFrame(ranks_out).to_csv(SAIDA / "ranks_medios.csv", index=False)
    V["friedman"] = linhas
    V["ranks"] = ranks_out
    V["comparison_summary"] = summ.to_dict(orient="records")


def defuzzificacao() -> None:
    linhas = []
    for metodo in ("centroid", "bisector", "mom"):
        fg = motor()
        fg.risco.defuzzify_method = metodo
        for cen in CENARIOS:
            df = ler(T08, cen)
            r = np.array([fg.simulate(u, i, d) for u, i, d in df[["umidade", "inclinacao", "dano"]].to_numpy()])
            cl = classe(r)
            linhas.append({"metodo": metodo, "cenario": cen,
                           "rho": stats.spearmanr(df["dano"], r).statistic, "R_media": r.mean(),
                           "amplitude": r.max() - r.min(), "fallback": len(fg.fallback_registro),
                           **{f"pct_{c}": 100 * (cl == c).mean() for c in CLASSES},
                           "classe_igual_centroide_pct": np.nan})
            if metodo == "centroid":
                V.setdefault("_cl_centroide", {})[cen] = cl.tolist()
            else:
                base = np.array(V["_cl_centroide"][cen])
                linhas[-1]["classe_igual_centroide_pct"] = 100 * (cl == base).mean()
    V.pop("_cl_centroide", None)
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDA / "defuzzificacao.csv", index=False)
    V["defuzzificacao"] = out.to_dict(orient="records")


def canonico_configs() -> None:
    linhas = []
    for cfg in MF_CONFIGS:
        fg = motor(shape_de(cfg))
        det = fg._simulate_single_with_details(0.72, 0, 0.68)
        r = det["risco_crisp"]
        linhas.append({"config": cfg, "R": r, "classe_cortes": classe(np.array([r]))[0],
                       "regras": "; ".join(f"{k} ({v:.2f})" for k, v in det["rule_firing_strengths"].items())})
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDA / "canonico_configs.csv", index=False)
    V["canonico_configs"] = out.to_dict(orient="records")


# ---------------------------------------------------------------- tarefa 7
def matriz() -> None:
    fg = motor()
    g = np.round(np.arange(0, 1.0 + 1e-9, 0.01), 2)
    linhas = []
    for inc in (0, 1):
        for u in g:
            for d in g:
                det = fg._simulate_single_with_details(float(u), inc, float(d))
                linhas.append({"I": inc, "U": u, "D": d, "R": round(det["risco_crisp"], 6),
                               "classe": classe(np.array([det["risco_crisp"]]))[0],
                               "n_regras": len(det["activated_rules"])})
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDA / "matriz_R_UD.csv", index=False)
    resumo = {}
    for inc in (0, 1):
        m = out[out.I == inc].pivot(index="U", columns="D", values="R").to_numpy()
        du, dd = np.diff(m, axis=0), np.diff(m, axis=1)
        resumo[f"I{inc}"] = {"R_min": m.min(), "R_max": m.max(), "pior_queda_U": du.min(), "pior_queda_D": dd.min(),
                             "n_queda_U_1e-3": int((du < -1e-3).sum()), "n_queda_D_1e-3": int((dd < -1e-3).sum()),
                             "sem_regra": int((out[out.I == inc].n_regras == 0).sum())}
    r0 = out[out.I == 0].R.to_numpy()
    r1 = out[out.I == 1].R.to_numpy()
    resumo["ganho_I"] = {"min": (r1 - r0).min(), "media": (r1 - r0).mean(), "max": (r1 - r0).max()}
    resumo["fallback"] = len(fg.fallback_registro)
    V["matriz"] = resumo


def trindade() -> None:
    if not TRINDADE_CSV.is_file():
        print("Leituras de Trindade (2025) ausentes (licença pendente): etapa pulada.")
        return
    fg = motor()
    df = fg.simulate_from_csv(sensor_csv=str(TRINDADE_CSV), umidade_col="Umidade",
                              inclinacao_col="Estado de Inclinação", cnn_csv=str(CNN_CSV),
                              is_sigmoid_intact=False, auto_align=True, align_seed=SEMENTE,
                              progress_bar=False)
    df.to_csv(SAIDA / "trindade88_resultados.csv", index=False)
    r = df["risco_crisp"].to_numpy()
    cl = classe(r)
    contagem = {}
    for s in df["activated_rules"]:
        for rid in s.split(";"):
            contagem[rid] = contagem.get(rid, 0) + 1
    res = {"n": len(df), "U_min": df.umidade.min(), "U_max": df.umidade.max(), "U_media": df.umidade.mean(),
           "U_mediana": df.umidade.median(), "I_inclinado": int(df.inclinacao.sum()),
           "D_media": df.dano.mean(), "R_media": r.mean(), "R_dp_pop": r.std(ddof=0), "R_dp_amostral": r.std(ddof=1),
           "R_min": r.min(), "R_max": r.max(),
           "regras_media": df.n_regras_ativadas.mean(), "regras_max": int(df.n_regras_ativadas.max()),
           "sem_regra": int((df.n_regras_ativadas == 0).sum()), "fallback": int(df.fallback_usado.sum()),
           "rho_D_R": stats.spearmanr(df.dano, r).statistic,
           **{f"n_{c}": int((cl == c).sum()) for c in CLASSES},
           **{f"pct_{c}": 100 * (cl == c).mean() for c in CLASSES},
           "regras_contagem": dict(sorted(contagem.items(), key=lambda x: -x[1]))}
    pd.DataFrame([{k: v for k, v in res.items() if k != "regras_contagem"}]).to_csv(
        SAIDA / "trindade88_resumo.csv", index=False)
    V["trindade88"] = res


# ---------------------------------------------------------------- tarefa 8
def ece(conf: np.ndarray, acerto: np.ndarray, n_bins: int = 10) -> float:
    bordas = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for k in range(n_bins):
        lo, hi = bordas[k], bordas[k + 1]
        m = (conf >= lo) & (conf <= hi) if k == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(acerto[m].mean() - conf[m].mean())
    return float(total)


def cnn() -> None:
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    df = pd.read_csv(CNN_CSV)
    y = df["filename"].str.contains("/damage/").astype(int).to_numpy()  # 1 = dano
    assert (y == 1 - df["true_class"].to_numpy()).all()
    yp = 1 - df["predicted_class"].to_numpy()
    p = df["p_damage"].to_numpy()
    conf = np.maximum(p, 1 - p)
    acerto = (y == yp).astype(float)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    rng = np.random.default_rng(SEMENTE)
    reps = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        reps.append(ece(conf[i], acerto[i], 10))
    res = {"n": len(y), "acuracia": accuracy_score(y, yp), "precisao": precision_score(y, yp),
           "revocacao": recall_score(y, yp), "f1": f1_score(y, yp),
           "auc_p_damage": roc_auc_score(y, p), "auc_rotulos": roc_auc_score(y, yp),
           "VP": int(tp), "FN": int(fn), "FP": int(fp), "VN": int(tn),
           "ece_10bins": ece(conf, acerto, 10), "ece_5bins": ece(conf, acerto, 5), "ece_15bins": ece(conf, acerto, 15),
           "ece_ic_inf": float(np.percentile(reps, 2.5)), "ece_ic_sup": float(np.percentile(reps, 97.5)),
           "confianca_media": conf.mean(), "p_damage_min": p.min(), "p_damage_max": p.max(),
           "direcao": "subconfiante" if conf.mean() < acerto.mean() else "sobreconfiante",
           "erro_unico": df.loc[y != yp, "filename"].tolist(), "erro_p_damage": p[y != yp].tolist()}
    pd.DataFrame([{k: v for k, v in res.items() if not isinstance(v, list)}]).to_csv(SAIDA / "cnn_metricas.csv", index=False)
    V["cnn"] = res


# ---------------------------------------------------------------- tarefa 9
def cruzamentos() -> None:
    x = np.linspace(0, 1, 1_000_001)
    mf = {t: fuzz.trimf(x, RISCO_MF_PARAMS_T08[t]["triangular"]) for t in CLASSES}
    linhas = []
    for a, b in zip(CLASSES[:-1], CLASSES[1:]):
        janela = (mf[a] > 0) & (mf[b] > 0)
        xi = x[janela][np.argmin(np.abs(mf[a][janela] - mf[b][janela]))]
        linhas.append({"par": f"{a}/{b}", "cruzamento": round(float(xi), 4),
                       "pertinencia": round(float(np.interp(xi, x, mf[a])), 4)})
    pd.DataFrame(linhas).to_csv(SAIDA / "cruzamentos_risco.csv", index=False)
    V["cruzamentos"] = linhas


def main() -> int:
    for etapa in (lote_t08, tabela6, ic_por_imagem, friedman, defuzzificacao, canonico_configs,
                  matriz, trindade, cnn, cruzamentos):
        print(f"- {etapa.__name__} ...", flush=True)
        etapa()

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))

    (SAIDA / "valores_k.json").write_text(json.dumps(V, ensure_ascii=False, indent=1, default=conv), encoding="utf-8")
    print(f"Gravado em {SAIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
