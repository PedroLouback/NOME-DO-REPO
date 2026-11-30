#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exemplo canônico da monografia.

Entradas: umidade U = 0,72; inclinação I = 0 (NORMAL); evidência de dano D = 0,68.
Saída esperada: risco R = 0,5772, classe Alto.

Uso, a partir da raiz deste repositório:
    python3 exemplo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "fuzzy_geotech"))

from fuzzy_geotech import FuzzyGeotech  # noqa: E402

U, I, D = 0.72, 0, 0.68

fg = FuzzyGeotech()
fg.load_t08_config()  # configuração adotada: umidade triangular, dano trapezoidal, risco triangular
fg.build_system()

R = fg.simulate(umidade=U, inclinacao=I, dano=D)
classe = fg.classify_risk(R)

print(f"U = {U:.2f}  I = {I}  D = {D:.2f}")
print(f"R = {R:.4f}".replace(".", ","))
print(f"Classe: {classe.capitalize()}")

assert abs(R - 0.5772) < 5e-5, f"R esperado 0,5772, obtido {R:.4f}"
assert classe == "alto"
print("OK: resultado igual ao do texto (R = 0,5772, Alto).")
