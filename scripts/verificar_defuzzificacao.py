#!/usr/bin/env python3
"""Compara centroide, bisector e MOM nos três cenários (configuração adotada, T08).

Motor com 18 regras e ombros na umidade.
Uso, a partir da raiz da Monografia::

    python3 scripts/verificar_defuzzificacao.py

Para cada método e cenário imprime rho(D, R) de Spearman, a média de R, a
amplitude e a distribuição das classes (cortes 0,225 / 0,525 / 0,775). As
entradas (U, I, D) são lidas dos Scen*_results.csv da T08.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "fuzzy_geotech"))
from fuzzy_geotech import FuzzyGeotech  # noqa: E402

logging.disable(logging.WARNING)
RES = next(c for c in (RAIZ / "fuzzy_geotech" / "results", RAIZ.parent / "TCC" / "fuzzy_geotech" / "results")
           if (c / "T08_tri_u_trap_d_risco").is_dir())
CORTES = (0.225, 0.525, 0.775)
CLASSES = np.array(["Baixo", "Moderado", "Alto", "Crítico"])

print(f"{'método':<9} {'cenário':<6} {'rho':>7} {'R médio':>8} {'ampl.':>6}  classes (B/M/A/C %)")
for metodo in ("centroid", "bisector", "mom"):
    fg = FuzzyGeotech()
    fg.load_t08_config()
    fg.build_system()
    fg.risco.defuzzify_method = metodo
    for cen in ("Scen1", "Scen2", "Scen3"):
        df = pd.read_csv(RES / "T08_tri_u_trap_d_risco" / f"{cen}_results.csv")
        r = np.array([fg.simulate(u, i, d) for u, i, d in df[["umidade", "inclinacao", "dano"]].to_numpy()])
        cl = CLASSES[np.digitize(r, CORTES)]
        pct = "/".join(f"{100 * (cl == c).mean():.1f}" for c in CLASSES)
        print(f"{metodo:<9} {cen:<6} {spearmanr(df['dano'], r).statistic:7.4f} {r.mean():8.4f} "
              f"{r.max() - r.min():6.3f}  {pct}")
