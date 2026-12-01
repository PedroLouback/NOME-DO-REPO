#!/usr/bin/env python3
"""Testes do motor fuzzy corrigido (18 regras, umidade com ombros).

Uso, a partir da raiz da Monografia::

    python3 scripts/testes_motor.py

Testes (todos na configuração adotada, a T08):
  (a) exemplo canônico (U = 0,72; I = 0; D = 0,68): R = 0,577, classe Alto,
      regras ativadas A3 0,60, M1 0,33, C2 0,20 e M3 0,20 (e só elas);
  (b) grade U, D de 0 a 1 com passo 0,01, para I = 0 e I = 1: nenhuma entrada
      sem regra (e o fallback nunca é chamado);
  (c) R não diminui quando I passa de 0 para 1 (tolerância 1e-6). Quando U ou
      D aumentam, R pode recuar um pouco nas transições entre termos (efeito do
      centroide do Mamdani). Critério aceito pelo
      autor em 2026-11-30: queda máxima de 0,02 em U e em D. O pior caso de
      cada direção, o número de pontos com queda e as quedas de classe são
      impressos;
  (d) U = 0 e U = 1 com pertinência > 0 em algum termo da umidade.

Também imprime, só como informação, (b) e (d) nas oito configurações do
Apêndice C. Sai com código 1 se algum teste da T08 falhar.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "fuzzy_geotech"))

import logging  # noqa: E402

import skfuzzy as fuzz  # noqa: E402
from fuzzy_geotech import FuzzyGeotech  # noqa: E402

TOL = 1e-6
TOL_UD = 0.02  # queda máxima aceita em U e D (decisão do autor, 2026-11-30)
PASSO = 0.01
GRADE = np.round(np.arange(0.0, 1.0 + PASSO / 2, PASSO), 2)


def motor_t08() -> FuzzyGeotech:
    fg = FuzzyGeotech()
    fg.load_t08_config()
    fg.build_system()
    return fg


def motor_config(shape_dict: dict) -> FuzzyGeotech:
    fg = FuzzyGeotech()
    fg.load_membership_functions(shape_dict)
    fg.build_system()
    return fg


def grade_risco(fg: FuzzyGeotech):
    """R[i, iu, id] e número de regras ativadas, para I em {0, 1}."""
    r = np.zeros((2, len(GRADE), len(GRADE)))
    n = np.zeros((2, len(GRADE), len(GRADE)), dtype=int)
    for ii, inc in enumerate((0, 1)):
        for iu, u in enumerate(GRADE):
            for idd, d in enumerate(GRADE):
                det = fg._simulate_single_with_details(float(u), inc, float(d))
                r[ii, iu, idd] = det["risco_crisp"]
                n[ii, iu, idd] = len(det["activated_rules"])
    return r, n


def teste_a(fg: FuzzyGeotech) -> bool:
    det = fg._simulate_single_with_details(0.72, 0, 0.68)
    r = det["risco_crisp"]
    classe = fg.classify_risk(r)
    forcas = det["rule_firing_strengths"]
    esperado = {"A3": 0.60, "M1": 0.33, "C2": 0.20, "M3": 0.20}
    ok = (
        round(r, 3) == 0.577
        and classe == "alto"
        and set(forcas) == set(esperado)
        and all(abs(forcas[k] - v) < 0.005 for k, v in esperado.items())
        and not det["fallback_usado"]
    )
    print(f"(a) exemplo canônico: R = {r:.4f} ({classe}); regras = "
          + ", ".join(f"{k} {v:.4f}" for k, v in sorted(forcas.items(), key=lambda x: -x[1]))
          + f" -> {'OK' if ok else 'FALHA'}")
    return ok


def teste_b(fg: FuzzyGeotech, n: np.ndarray) -> bool:
    sem_regra = int((n == 0).sum())
    fb = len(fg.fallback_registro)
    ok = sem_regra == 0 and fb == 0
    print(f"(b) grade {len(GRADE)}x{len(GRADE)}x2 = {n.size} entradas: sem regra = {sem_regra}; "
          f"fallback chamado = {fb}; regras ativadas por entrada: mín {n.min()}, máx {n.max()} "
          f"-> {'OK' if ok else 'FALHA'}")
    return ok


def classe_idx(r: np.ndarray) -> np.ndarray:
    return np.digitize(r, [0.225, 0.525, 0.775])


def teste_c(r: np.ndarray) -> tuple[bool, dict]:
    info = {}
    linhas = []
    c = classe_idx(r)
    ok = True
    for nome, eixo in (("U", 1), ("D", 2)):
        d = np.diff(r, axis=eixo)
        pior = float(d.min())
        idx = np.unravel_index(d.argmin(), d.shape)
        if eixo == 1:
            onde = f"I={idx[0]}, U {GRADE[idx[1]]:.2f}->{GRADE[idx[1]+1]:.2f}, D={GRADE[idx[2]]:.2f}"
        else:
            onde = f"I={idx[0]}, U={GRADE[idx[1]]:.2f}, D {GRADE[idx[2]]:.2f}->{GRADE[idx[2]+1]:.2f}"
        n6 = int((d < -TOL).sum())
        n3 = int((d < -1e-3).sum())
        nc = int((np.diff(c, axis=eixo) < 0).sum())
        info[nome] = {"pior": pior, "onde": onde, "n_1e-6": n6, "n_1e-3": n3, "quedas_classe": nc}
        okd = pior >= -TOL_UD
        ok &= okd
        linhas.append(f"    {nome} aumenta: pior variação = {pior:+.4f} em {onde}; pontos com queda > 1e-6: {n6}; "
                      f"> 1e-3: {n3}; quedas de classe: {nc} -> {'OK' if okd else 'FALHA'} (limite {TOL_UD})")
    di = r[1] - r[0]
    pior_i = float(di.min())
    idx = np.unravel_index(di.argmin(), di.shape)
    oki = pior_i >= -TOL
    ok &= oki
    nci = int((c[1] < c[0]).sum())
    info["I"] = {"pior": pior_i, "onde": f"U={GRADE[idx[0]]:.2f}, D={GRADE[idx[1]]:.2f}",
                 "ganho_medio": float(di.mean()), "ganho_max": float(di.max()), "quedas_classe": nci}
    linhas.append(f"    I 0->1:    pior variação = {pior_i:+.2e} em U={GRADE[idx[0]]:.2f}, D={GRADE[idx[1]]:.2f}; "
                  f"ganho médio = {di.mean():+.4f}; máx = {di.max():+.4f}; quedas de classe: {nci} -> {'OK' if oki else 'FALHA'}")
    print(f"(c) monotonicidade -> {'OK' if ok else 'FALHA'}")
    for linha in linhas:
        print(linha)
    return ok, info


def pertinencias_extremos(fg: FuzzyGeotech) -> dict:
    res = {}
    for u in (0.0, 1.0):
        res[u] = {t: float(fuzz.interp_membership(fg.umidade.universe, fg.umidade[t].mf, u))
                  for t in fg.umidade.terms}
    return res


def teste_d(fg: FuzzyGeotech) -> bool:
    res = pertinencias_extremos(fg)
    ok = all(max(v.values()) > 0 for v in res.values())
    txt = "; ".join(f"U={u:g}: " + ", ".join(f"{t} {m:.2f}" for t, m in v.items()) for u, v in res.items())
    print(f"(d) extremos da umidade: {txt} -> {'OK' if ok else 'FALHA'}")
    return ok


def informativo_configs() -> None:
    sys.path.insert(0, str(RAIZ / "fuzzy_geotech"))
    from run_comparison import MF_CONFIGS  # noqa: E402
    print("\nInformativo — oito configurações do Apêndice C (grade passo 0,05):")
    logging.disable(logging.WARNING)  # o fallback é esperado em algumas configurações
    g = np.round(np.arange(0, 1.0001, 0.05), 2)
    for nome, cfg in MF_CONFIGS.items():
        fg = motor_config({k: cfg[k] for k in ("umidade", "inclinacao", "dano", "risco")})
        sem = 0
        for inc in (0, 1):
            for u in g:
                for d in g:
                    if not fg._simulate_single_with_details(float(u), inc, float(d))["activated_rules"]:
                        sem += 1
        ext = pertinencias_extremos(fg)
        ext_ok = all(max(v.values()) > 0 for v in ext.values())
        print(f"  {nome:<24} sem regra: {sem:>3} de {2 * len(g) ** 2}; extremos U com pertinência: {'sim' if ext_ok else 'NÃO'}")


def grava_json(dados: dict) -> None:
    """Grava o resultado em <results>/analises/testes_motor.json."""
    import json
    for cand in (RAIZ / "fuzzy_geotech" / "results", RAIZ.parent / "TCC" / "fuzzy_geotech" / "results"):
        if cand.is_dir():
            destino = cand / "analises"
            destino.mkdir(exist_ok=True)
            (destino / "testes_motor.json").write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"Resultado gravado em {destino / 'testes_motor.json'}")
            return


def main() -> int:
    fg = motor_t08()
    ok_a = teste_a(fg)
    fg = motor_t08()  # registro de fallback limpo
    r, n = grade_risco(fg)
    ok_b = teste_b(fg, n)
    ok_c, info_c = teste_c(r)
    ok_d = teste_d(fg)
    if "--rapido" not in sys.argv:
        informativo_configs()
    tudo = ok_a and ok_b and ok_c and ok_d
    print(f"\nRESULTADO: {'TODOS OS TESTES PASSARAM' if tudo else 'HÁ FALHAS'}")
    grava_json({"a": ok_a, "b": ok_b, "c": ok_c, "d": ok_d, "todos": tudo,
                "c_detalhe": info_c, "b_sem_regra": int((n == 0).sum()),
                "b_regras_min": int(n.min()), "b_regras_max": int(n.max()),
                "d_extremos": {str(k): v for k, v in pertinencias_extremos(fg).items()}})
    return 0 if tudo else 1


if __name__ == "__main__":
    raise SystemExit(main())
