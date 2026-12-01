#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
fuzzy_geotech.py
================

Módulo Python que implementa o sistema de inferência fuzzy (tipo Mamdani)
para monitoramento geotécnico de taludes, conforme descrito no TCC
"Integração IoT (LoRa) + CNN + lógica fuzzy para monitoramento geotécnico de taludes".

Funcionalidades
---------------
* Construção de funções de pertinência para as variáveis de entrada
  **umidade do solo**, **inclinação do talude** (binária, sem MF) e
  **evidência de dano da CNN**, bem como a variável de saída
  **risco geotécnico**.
* Definição da base de regras fuzzy (conforme o Apêndice A do TCC).
* Simulação puntual ou em grade de valores de entrada, retornando o índice de risco
  (valor crisp) e, opcionalmente, os graus de pertinência nas regras ativadas.
* Funções de plotagem para visualizar as funções de pertinência e superfícies de
  entrada-saída.
* Exportação dos resultados de simulação para CSV.
* Carregamento de saída real da CNN (conversão automática p_intact → p_damage).
* Geração de saída simulada da CNN com modo "cnn_like" que imita o classificador
  binário de Araujo et al. (2024) (AUC=0.99, distribuição bimodal).
* Classificação crisp do risco baseada nos cruzamentos das MFs (coerente com a semântica fuzzy).

Dependências
------------
* numpy
* pandas
* matplotlib
* scikit-fuzzy (pip install -U scikit-fuzzy)

Uso rápido
----------
>>> from fuzzy_geotech import FuzzyGeotech
>>> fg = FuzzyGeotech()
>>> fg.load_t08_config()  # Carrega configuração T08 do TCC
>>> fg.build_system()
>>> risco = fg.simulate(umidade=0.72, inclinacao=0, dano=0.68)
>>> print(f"Índice de risco crisp: {risco:.3f}")
>>> classe = fg.classify_risk(risco)
>>> print(f"Classe linguística: {classe}")
"""

from __future__ import annotations

import json
import pathlib
from typing import Dict, List, Tuple, Union, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ======================================================================
# PARÂMETROS T08 — Configuração adotada no TCC (Apêndice B)
# Todas as variáveis normalizadas no intervalo [0, 1]
# ======================================================================

# Umidade do solo (U): família triangular com ombros nos extremos (D015, 2026-11-30)
# Baixa: trap(0.00; 0.00; 0.17; 0.50)   ombro à esquerda: U = 0 tem pertinência 1
# Média: triang(0.17; 0.50; 0.83)
# Alta:  trap(0.50; 0.83; 1.00; 1.00)   ombro à direita: U = 1 tem pertinência 1
# Antes da D015 (até 2026-11-29): Baixa = triang(0; 0,17; 0,50) e Alta = triang(0,50; 0,83; 1),
# o que deixava U = 0 e U = 1 sem pertinência em nenhum termo.
# A D015 vale para todas as configurações em que a umidade usa a família
# triangular (T02, parte _tri da T05, T06 e T08). Uma lista com 4 pontos na
# chave "triangular" é construída com trapmf (ombro).
UMIDADE_MF_PARAMS_T08 = {
    "baixo": {
        "triangular": [0.00, 0.00, 0.17, 0.50],  # ombro (D015)
        "trapezoidal": [0.00, 0.00, 0.30, 0.50],  # Para compatibilidade outras configs
    },
    "medio": {
        "triangular": [0.17, 0.50, 0.83],
        "trapezoidal": [0.17, 0.40, 0.60, 0.83],
    },
    "alto": {
        "triangular": [0.50, 0.83, 1.00, 1.00],  # ombro (D015)
        "trapezoidal": [0.50, 0.83, 1.00, 1.00],
    },
}

# Inclinação do talude (I): BINÁRIA — NORMAL=0, INCLINADO=1
# CONFORME TCC: "entrada binária, sem função de pertinência associada"
# Participa das regras como condição discreta (0 = baixa, 1 = alta)
# NÃO há funções de pertinência para esta variável.

# Dano (D): evidência de dano da CNN [0, 1] — T08 usa trapezoidal
# Baixo:  trap(0.00; 0.00; 0.15; 0.35)
# Médio:  trap(0.20; 0.40; 0.60; 0.80)
# Alto:   trap(0.65; 0.80; 1.00; 1.00)
DANO_MF_PARAMS_T08 = {
    "baixo": {
        "trapezoidal": [0.00, 0.00, 0.15, 0.35],
        "triangular": [0.00, 0.00, 0.35],
    },
    "medio": {
        "trapezoidal": [0.20, 0.40, 0.60, 0.80],
        "triangular": [0.25, 0.50, 0.75],
    },
    "alto": {
        "trapezoidal": [0.65, 0.80, 1.00, 1.00],
        "triangular": [0.75, 1.00, 1.00],
    },
}

# Risco (R): índice de risco geotécnico [0, 1] — T08 usa triangular
# Baixo:      triang(0.00; 0.00; 0.30)
# Moderado:   triang(0.15; 0.40; 0.60)
# Alto:       triang(0.40; 0.65; 0.85)
# Crítico:    triang(0.70; 1.00; 1.00)
RISCO_MF_PARAMS_T08 = {
    "baixo": {
        "triangular": [0.00, 0.00, 0.30],
        "trapezoidal": [0.00, 0.00, 0.20, 0.35],
    },
    "moderado": {
        "triangular": [0.15, 0.40, 0.60],
        "trapezoidal": [0.00, 0.20, 0.60, 0.80],
    },
    "alto": {
        "triangular": [0.40, 0.65, 0.85],
        "trapezoidal": [0.40, 0.60, 0.80, 1.00],
    },
    "critico": {
        "triangular": [0.70, 1.00, 1.00],
        "trapezoidal": [0.70, 1.00, 1.00, 1.00],
    },
}

# Cruzamentos das MFs T08 (usados para classificação crisp coerente)
# Baixo/Moderado: μ_Baixo(R) = μ_Moderado(R) em R = 0.225
# Moderado/Alto:  μ_Moderado(R) = μ_Alto(R) em R = 0.525
# Alto/Crítico:   μ_Alto(R) = μ_Crítico(R) em R = 0.775
RISCO_CROSSOVERS_T08 = {
    "baixo_moderado": 0.225,
    "moderado_alto": 0.525,
    "alto_critico": 0.775,
}

# Mapeamento de variáveis para seus parâmetros T08
MF_PARAMS_MAP_T08 = {
    "umidade": UMIDADE_MF_PARAMS_T08,
    "dano": DANO_MF_PARAMS_T08,
    "risco": RISCO_MF_PARAMS_T08,
}

# Termos padrão por variável
DEFAULT_TERMS = {
    "umidade": ["baixo", "medio", "alto"],
    "dano": ["baixo", "medio", "alto"],
    "risco": ["baixo", "moderado", "alto", "critico"],
}

# Para compatibilidade com configs antigas (T01-T07)
MF_PARAMS_MAP_LEGACY = {
    "umidade": {
        "baixo": {"trapezoidal": [0.0, 0.0, 0.55, 0.60], "triangular": [0.0, 0.40, 0.60]},
        "medio": {"triangular": [0.55, 0.68, 0.75], "trapezoidal": [0.50, 0.60, 0.72, 0.80]},
        "alto": {"trapezoidal": [0.70, 0.75, 0.90, 1.0], "triangular": [0.60, 0.75, 1.0]},
    },
    "inclinacao": {
        "baixo": {"trapezoidal": [0.0, 0.0, 0.20, 0.30], "triangular": [0.0, 0.0, 0.30]},
        "alto": {"trapezoidal": [0.70, 1.0, 1.0, 1.0], "triangular": [0.70, 1.0, 1.0]},
    },
    "dano": DANO_MF_PARAMS_T08,
    "risco": {
        "baixo": {"trapezoidal": [0.0, 0.0, 0.2, 0.35], "triangular": [0.0, 0.0, 0.35]},
        "moderado": {"triangular": [0.2, 0.45, 0.7], "trapezoidal": [0.0, 0.2, 0.6, 0.8]},
        "alto": {"triangular": [0.5, 0.75, 0.9], "trapezoidal": [0.5, 0.7, 0.95, 1.0]},
        "critico": {"trapezoidal": [0.8, 0.9, 1.0, 1.0], "triangular": [0.8, 1.0, 1.0]},
    },
}

DEFAULT_TERMS_LEGACY = {
    "umidade": ["baixo", "medio", "alto"],
    "inclinacao": ["baixo", "alto"],
    "dano": ["baixo", "medio", "alto"],
    "risco": ["baixo", "moderado", "alto", "critico"],
}


# ======================================================================
# BASE DE REGRAS — D014 (2026-11-30): 18 regras, uma por combinação
# Fonte única: claude/plano-correcao-banca-2026-11-30.md, seção 2 (= Regras.md,
# "Base corrigida (D014)"). A1 foi fundida em C2 (mesmo antecedente); o ID A1
# fica vago. Regras novas: A5, A6, M5, M6, M7.
# Critério das novas: com inclinação alta, o risco fica um nível acima do caso
# com inclinação baixa, mesma umidade e mesmo dano.
# Colunas: (ID, umidade, inclinação, dano, risco)
# ======================================================================
REGRAS_D014: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("C1", "alto",  "alta",  "alto",  "critico"),
    ("C2", "alto",  "baixa", "alto",  "critico"),
    ("C3", "alto",  "alta",  "medio", "critico"),
    ("A2", "medio", "alta",  "alto",  "alto"),
    ("A3", "alto",  "baixa", "medio", "alto"),
    ("A4", "medio", "alta",  "medio", "alto"),
    ("A5", "baixo", "alta",  "alto",  "alto"),
    ("A6", "alto",  "alta",  "baixo", "alto"),
    ("M1", "medio", "baixa", "medio", "moderado"),
    ("M2", "alto",  "baixa", "baixo", "moderado"),
    ("M3", "medio", "baixa", "alto",  "moderado"),
    ("M4", "baixo", "baixa", "alto",  "moderado"),
    ("M5", "baixo", "alta",  "baixo", "moderado"),
    ("M6", "baixo", "alta",  "medio", "moderado"),
    ("M7", "medio", "alta",  "baixo", "moderado"),
    ("B1", "baixo", "baixa", "baixo", "baixo"),
    ("B2", "medio", "baixa", "baixo", "baixo"),
    ("B3", "baixo", "baixa", "medio", "baixo"),
)
REGRAS_IDS: Tuple[str, ...] = tuple(r[0] for r in REGRAS_D014)

# Fallback (D016): só proteção contra entrada inválida. Com a base completa,
# toda entrada válida (U e D em [0, 1], I em {0, 1}) ativa pelo menos uma regra.
# Quando é chamado, o motor registra o motivo em `fallback_registro` e no log.
FALLBACK_RISCO = 0.75

import logging as _logging
_logger = _logging.getLogger("fuzzy_geotech")


def _mf_family(universe: np.ndarray, params) -> np.ndarray:
    """Constrói a MF: 3 pontos = trimf; 4 pontos = trapmf.

    Na família triangular, os termos dos extremos da umidade têm 4 pontos
    (ombro, D015) e por isso são construídos com trapmf.
    """
    if len(params) == 3:
        return fuzz.trimf(universe, params)
    if len(params) == 4:
        return fuzz.trapmf(universe, params)
    raise ValueError(f"Parâmetros de MF inválidos: {params}")


# ======================================================================
# Main class
# ======================================================================
class FuzzyGeotech:
    """
    Classe que encapsula todo o sistema fuzzy de risco geotécnico.

    Esta classe implementa a configuração T08 do TCC (triangular para umidade e risco,
    trapezoidal para dano, inclinação binária sem MF) e permite configurações alternativas.

    Parameters
    ----------
    csv_path : str or pathlib.Path, optional
        Caminho para CSV de configuração (não usado para T08, mantido para compatibilidade).
    use_t08 : bool, default True
        Se True, usa parâmetros T08 do TCC. Se False, usa parâmetros legados (Fuzzificação.md).
    """

    def __init__(
        self,
        csv_path: Optional[Union[str, pathlib.Path]] = None,
        use_t08: bool = True,
    ):
        self.csv_path = pathlib.Path(csv_path) if csv_path else None
        self._df_raw = None
        if self.csv_path:
            self._df_raw = self._read_fuzzy_config(self.csv_path)

        self.use_t08 = use_t08
        self._params_map = MF_PARAMS_MAP_T08 if use_t08 else MF_PARAMS_MAP_LEGACY
        self._default_terms = DEFAULT_TERMS if use_t08 else DEFAULT_TERMS_LEGACY

        # Configuração de formas das MFs (preenchida em load_membership_functions)
        self.shape_config: Dict[str, Union[str, Dict[str, str]]] | None = None
        self._resolved_shapes: Dict[str, Dict[str, str]] = {}
        self._both_mode_vars: set = set()

        # Objetos do controle fuzzy
        self.umidade: ctrl.Antecedent | None = None
        self.inclinacao: ctrl.Antecedent | None = None  # Para compatibilidade (binary)
        self.dano: ctrl.Antecedent | None = None
        self.risco: ctrl.Consequent | None = None
        self.system: ctrl.ControlSystem | None = None
        self.simulation: ctrl.ControlSystemSimulation | None = None

        # Regras fuzzy (IDs na ordem de self.system.rules; D014)
        self._rule_labels = list(REGRAS_IDS)

        # Registro das chamadas ao fallback (D016): lista de dicts com entrada e motivo
        self.fallback_registro: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public API — Configuração T08 (recomendada)
    # ------------------------------------------------------------------
    def load_t08_config(self) -> None:
        """
        Carrega a configuração T08 do TCC:
        - Umidade: triangular (baixo, médio, alto)
        - Dano: trapezoidal (baixo, médio, alto)
        - Risco: triangular (baixo, moderado, alto, crítico)
        - Inclinação: binária (sem MF)
        """
        self.use_t08 = True
        self._params_map = MF_PARAMS_MAP_T08
        self._default_terms = DEFAULT_TERMS

        shape_dict = {
            "umidade": "triangular",
            "dano": "trapezoidal",
            "risco": "triangular",
        }
        self.load_membership_functions(shape_dict)

    def load_legacy_config(self) -> None:
        """
        Carrega configuração legada (Fuzzificação.md) para compatibilidade.
        Inclui MFs para inclinação.
        """
        self.use_t08 = False
        self._params_map = MF_PARAMS_MAP_LEGACY
        self._default_terms = DEFAULT_TERMS_LEGACY

        shape_dict = {
            "umidade": "trapezoidal",
            "inclinacao": "trapezoidal",
            "dano": "trapezoidal",
            "risco": "trapezoidal",
        }
        self.load_membership_functions(shape_dict)

    def load_membership_functions(
        self,
        shape_dict: Dict[str, Union[str, Dict[str, str]]],
    ) -> None:
        """
        Define o tipo de função de pertinência para cada variável e/ou conjunto.

        Parameters
        ----------
        shape_dict : dict
            Configuração de formas. Suporta:
            1. Variável-padrão: {"umidade": "triangular", "dano": "trapezoidal"}
            2. Por conjunto: {"umidade": {"baixo": "triangular", "medio": "triangular"}}
            3. Misto: {"umidade": "triangular", "umidade_overrides": {"medio": "trapezoidal"}}

            Valores válidos: "triangular", "trapezoidal", "both".
            "both" cria ambas as formas com sufixos _trap e _tri.
        """
        self.shape_config = shape_dict
        self._resolved_shapes = {}
        self._both_mode_vars = set()

        for var_name in self._default_terms:
            var_config = shape_dict.get(var_name, "triangular" if self.use_t08 else "trapezoidal")
            overrides = shape_dict.get(f"{var_name}_overrides", {})

            terms = self._default_terms[var_name]
            resolved = {}

            if isinstance(var_config, str):
                base_shape = var_config
                for term in terms:
                    resolved[term] = overrides.get(term, base_shape)
            elif isinstance(var_config, dict):
                for term in terms:
                    resolved[term] = var_config.get(term, overrides.get(term, "triangular" if self.use_t08 else "trapezoidal"))
            else:
                raise ValueError(f"Configuração inválida para {var_name}: {var_config}")

            self._resolved_shapes[var_name] = resolved

            if any(v == "both" for v in resolved.values()):
                self._both_mode_vars.add(var_name)

    def _get_term_name(self, var_name: str, term: str) -> str:
        """Retorna o nome do termo considerando modo 'both'."""
        if var_name in self._both_mode_vars:
            shape = self._resolved_shapes[var_name].get(term, "triangular")
            if shape == "both":
                return term
            return term
        return term

    def _get_active_shape(self, var_name: str, term: str) -> str:
        """Retorna a forma ativa para um termo (resolve 'both' para a forma primária)."""
        shape = self._resolved_shapes.get(var_name, {}).get(term, "triangular" if self.use_t08 else "trapezoidal")
        if shape == "both":
            return "trapezoidal" if not self.use_t08 else "triangular"
        return shape

    def _get_rule_term(self, var_name: str, term: str) -> str:
        """Retorna o nome do termo a ser usado nas regras (primário no modo both)."""
        if var_name in self._both_mode_vars:
            shape = self._resolved_shapes[var_name].get(term, "triangular")
            if shape == "both":
                return f"{term}_trap"  # Primária: trapezoidal no modo legacy
        return term

    # ------------------------------------------------------------------
    # Construção do sistema fuzzy
    # ------------------------------------------------------------------
    def build_system(self) -> None:
        """
        Constrói o sistema de controle fuzzy (universos, funções de pertinência
        e base de regras) a partir dos parâmetros carregados.
        """
        if not self._resolved_shapes:
            raise RuntimeError(
                "Você deve chamar `load_membership_functions` ou `load_t08_config` antes de construir o sistema."
            )

        # --- Universos -------------------------------------------------
        self.umidade = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "umidade")
        self.dano = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "dano")
        self.risco = ctrl.Consequent(np.arange(0, 1.01, 0.01), "risco")

        # Inclinação: variável binária dummy para compatibilidade com scikit-fuzzy
        # Na T08, NÃO há fuzzificação — entra direto nas regras como 0 ou 1
        if self.use_t08:
            self.inclinacao = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "inclinacao")
            # Cria MFs degeneradas só para permitir referência nas regras
            self.inclinacao["baixa"] = fuzz.trapmf(self.inclinacao.universe, [0.0, 0.0, 0.0, 0.5])
            self.inclinacao["alta"] = fuzz.trapmf(self.inclinacao.universe, [0.5, 1.0, 1.0, 1.0])
        else:
            self.inclinacao = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "inclinacao")
            self._build_membership_functions("inclinacao", self.inclinacao, self._params_map["inclinacao"])

        # --- Funções de pertinência para cada variável -----------------
        self._build_membership_functions("umidade", self.umidade, self._params_map["umidade"])
        self._build_membership_functions("dano", self.dano, self._params_map["dano"])
        self._build_membership_functions("risco", self.risco, self._params_map["risco"])

        # --- Base de regras (D014: 18 regras, uma por combinação) -------
        # Montada a partir de REGRAS_D014, na mesma ordem dos IDs. A ordem dos
        # antecedentes não altera o resultado (E = mínimo).
        rules = []
        for _rid, u_t, i_t, d_t, r_t in REGRAS_D014:
            rule = ctrl.Rule(
                self.umidade[self._get_rule_term("umidade", u_t)]
                & self.inclinacao[i_t]  # inclinação sempre usa os termos base
                & self.dano[self._get_rule_term("dano", d_t)],
                self.risco[self._get_rule_term("risco", r_t)],
                label=_rid,
            )
            rules.append(rule)

        # Sem regra de fallback no motor fuzzy: a proteção (D016) fica em
        # simulate() / _simulate_single_with_details() e é registrada.
        self.system = ctrl.ControlSystem(rules)
        self.simulation = ctrl.ControlSystemSimulation(self.system)

    def _build_membership_functions(self, var_name: str, var_obj: ctrl.Antecedent | ctrl.Consequent, params_map: Dict) -> None:
        """Constrói funções de pertinência para uma variável conforme configuração resolvida."""
        resolved = self._resolved_shapes[var_name]
        terms = self._default_terms[var_name]

        for term in terms:
            shape = resolved.get(term, "triangular" if self.use_t08 else "trapezoidal")
            term_params = params_map[term]

            if shape == "both":
                trap_params = term_params["trapezoidal"]
                tri_params = term_params["triangular"]
                trap_name = f"{term}_trap"
                tri_name = f"{term}_tri"
                var_obj[trap_name] = fuzz.trapmf(var_obj.universe, trap_params)
                var_obj[tri_name] = _mf_family(var_obj.universe, tri_params)
            else:
                params = term_params[shape]
                var_obj[term] = _mf_family(var_obj.universe, params)

    # ------------------------------------------------------------------
    # Classificação crisp baseada nos cruzamentos das MFs (T08)
    # ------------------------------------------------------------------
    def classify_risk(self, risco_crisp: float) -> str:
        """
        Classifica o valor crisp de risco em rótulo linguístico baseado nos
        cruzamentos das MFs da configuração T08 (coerência semântica).
        
        Se não estiver usando T08, usa cortes uniformes (0.25, 0.50, 0.75).
        
        Returns
        -------
        str
            "baixo", "moderado", "alto" ou "critico"
        """
        if self.use_t08:
            crossovers = RISCO_CROSSOVERS_T08
            if risco_crisp < crossovers["baixo_moderado"]:
                return "baixo"
            elif risco_crisp < crossovers["moderado_alto"]:
                return "moderado"
            elif risco_crisp < crossovers["alto_critico"]:
                return "alto"
            else:
                return "critico"
        else:
            # Cortes legados uniformes
            if risco_crisp < 0.25:
                return "baixo"
            elif risco_crisp < 0.50:
                return "moderado"
            elif risco_crisp < 0.75:
                return "alto"
            else:
                return "critico"

    def get_risk_class_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Retorna os intervalos de classificação de risco."""
        if self.use_t08:
            return {
                "baixo": (0.0, RISCO_CROSSOVERS_T08["baixo_moderado"]),
                "moderado": (RISCO_CROSSOVERS_T08["baixo_moderado"], RISCO_CROSSOVERS_T08["moderado_alto"]),
                "alto": (RISCO_CROSSOVERS_T08["moderado_alto"], RISCO_CROSSOVERS_T08["alto_critico"]),
                "critico": (RISCO_CROSSOVERS_T08["alto_critico"], 1.0),
            }
        else:
            return {
                "baixo": (0.0, 0.25),
                "moderado": (0.25, 0.50),
                "alto": (0.50, 0.75),
                "critico": (0.75, 1.0),
            }

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def load_sensor_data(
        self,
        csv_path: Union[str, pathlib.Path],
        umidade_col: Optional[str] = None,
        inclinacao_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Carrega dados de sensores a partir de CSV.

        Parameters
        ----------
        csv_path : str or Path
            Caminho para o CSV com colunas de umidade e inclinação.
        umidade_col : str, optional
            Nome da coluna de umidade. Auto-detecta se None.
        inclinacao_col : str, optional
            Nome da coluna de inclinação. Auto-detecta se None.

        Returns
        -------
        pd.DataFrame
            Colunas: timestamp (se houver), umidade (0-1), inclinacao (0/1)
        """
        df = pd.read_csv(csv_path)

        # Auto-detecta coluna de umidade
        if umidade_col is None:
            for candidate in ["Umidade_pct", "Umidade", "umidade", "humidity", "moisture"]:
                if candidate in df.columns:
                    umidade_col = candidate
                    break
        if umidade_col is None:
            raise ValueError("Coluna de umidade não encontrada. Especifique 'umidade_col'.")

        # Auto-detecta coluna de inclinação
        if inclinacao_col is None:
            for candidate in ["Estado de Inclinação", "Inclinacao", "inclinacao", "inclination"]:
                for col in df.columns:
                    if candidate.lower() in col.lower():
                        inclinacao_col = col
                        break
                if inclinacao_col:
                    break
        if inclinacao_col is None:
            raise ValueError("Coluna de inclinação não encontrada. Especifique 'inclinacao_col'.")

        # Normaliza umidade
        umidade_vals = df[umidade_col].astype(str).str.replace(",", ".").astype(float)
        if umidade_vals.max() > 1.5:
            umidade_vals = umidade_vals / 100.0
        umidade_vals = umidade_vals.clip(0, 1)

        # Normaliza inclinação
        inclinacao_raw = df[inclinacao_col]
        is_string = (inclinacao_raw.dtype == object or 
                     str(inclinacao_raw.dtype) == 'str' or
                     inclinacao_raw.dtype.name in ['object', 'string'])
        if is_string:
            inclinacao_vals = inclinacao_raw.str.upper().map({"NORMAL": 0.0, "INCLINADO": 1.0})
            if inclinacao_vals.isna().any():
                raise ValueError("Valores de inclinação inválidos. Use NORMAL/INCLINADO ou 0/1.")
        else:
            inclinacao_vals = inclinacao_raw.astype(float).clip(0, 1)

        # Timestamp opcional
        timestamp_col = None
        for candidate in ["Timestamp", "Timestamp T.", "timestamp", "Data", "Hora"]:
            if candidate in df.columns:
                timestamp_col = candidate
                break

        result = pd.DataFrame({
            "umidade": umidade_vals.values,
            "inclinacao": inclinacao_vals.values,
        })
        if timestamp_col:
            result["timestamp"] = df[timestamp_col].values

        return result

    def generate_simulated_cnn_output(
        self,
        n_samples: int,
        umidade_values: Optional[np.ndarray] = None,
        distribution: str = "scenario_based",
        **dist_params
    ) -> np.ndarray:
        """
        Gera evidências de dano simuladas da CNN.
        """
        if distribution == "scenario_based":
            if umidade_values is None:
                raise ValueError("scenario_based requer 'umidade_values'")
            umidade_arr = np.asarray(umidade_values)
            damage = np.zeros(n_samples)
            mask_low = umidade_arr < 0.5
            damage[mask_low] = np.random.beta(2, 8, mask_low.sum())
            mask_med = (umidade_arr >= 0.5) & (umidade_arr < 0.75)
            damage[mask_med] = np.random.beta(5, 3, mask_med.sum())
            mask_high = umidade_arr >= 0.75
            damage[mask_high] = np.random.beta(8, 2, mask_high.sum())
            return np.clip(damage, 0, 1)

        elif distribution == "beta":
            alpha = dist_params.get("alpha", 2)
            beta = dist_params.get("beta", 5)
            return np.random.beta(alpha, beta, n_samples)

        elif distribution == "uniform":
            low = dist_params.get("low", 0.0)
            high = dist_params.get("high", 1.0)
            return np.random.uniform(low, high, n_samples)

        elif distribution == "bimodal":
            n_half = n_samples // 2
            low_damage = np.random.beta(2, 8, n_half)
            high_damage = np.random.beta(8, 2, n_samples - n_half)
            combined = np.concatenate([low_damage, high_damage])
            np.random.shuffle(combined)
            return combined

        elif distribution == "cnn_like":
            n_half = n_samples // 2
            intact = np.random.beta(2, 8, n_half)
            damage_class = np.random.beta(8, 2, n_samples - n_half)
            combined = np.concatenate([intact, damage_class])
            np.random.shuffle(combined)
            return np.clip(combined, 0, 1)

        else:
            raise ValueError(f"Distribuição desconhecida: {distribution}")

    def load_cnn_output(
        self,
        csv_path: Union[str, pathlib.Path],
        damage_col: str = "p_damage",
        timestamp_col: Optional[str] = None,
        is_sigmoid_intact: bool = True,
    ) -> np.ndarray:
        """
        Carrega evidências de dano de CSV da CNN.
        """
        df = pd.read_csv(csv_path)
        if damage_col not in df.columns:
            raise ValueError(f"Coluna '{damage_col}' não encontrada. Colunas: {list(df.columns)}")
        vals = df[damage_col].astype(float).clip(0, 1).values
        if is_sigmoid_intact:
            vals = 1.0 - vals
        return vals

    # ------------------------------------------------------------------
    # Simulation helpers
    # ------------------------------------------------------------------
    def _validar_entrada(self, umidade: float, inclinacao: float, dano: float) -> Optional[str]:
        """Devolve o motivo se a entrada for inválida; None se for válida."""
        valores = {"umidade": umidade, "inclinacao": inclinacao, "dano": dano}
        for nome, valor in valores.items():
            try:
                v = float(valor)
            except (TypeError, ValueError):
                return f"{nome} não numérica ({valor!r})"
            if not np.isfinite(v):
                return f"{nome} não finita ({valor!r})"
        if not (0.0 <= float(umidade) <= 1.0):
            return f"umidade fora de [0, 1] ({umidade})"
        if not (0.0 <= float(dano) <= 1.0):
            return f"dano fora de [0, 1] ({dano})"
        if float(inclinacao) not in (0.0, 1.0):
            return f"inclinação diferente de 0 ou 1 ({inclinacao})"
        return None

    def _registrar_fallback(self, umidade, inclinacao, dano, motivo: str) -> float:
        """Registra a chamada ao fallback (D016) e devolve o risco de proteção."""
        self.fallback_registro.append(
            {"umidade": umidade, "inclinacao": inclinacao, "dano": dano, "motivo": motivo}
        )
        _logger.warning(
            "Fallback chamado (U=%r, I=%r, D=%r): %s -> R = %.2f",
            umidade, inclinacao, dano, motivo, FALLBACK_RISCO,
        )
        return FALLBACK_RISCO

    def _inferir(self, umidade: float, inclinacao: float, dano: float) -> Tuple[float, Dict[str, float], Optional[str]]:
        """
        Núcleo da inferência. Devolve (risco, forças de disparo por ID, motivo do fallback).

        O fallback (D016) só é chamado quando a entrada é inválida ou, por
        proteção, quando nenhuma regra dispara. Com a base completa (D014) e as
        MFs com ombros (D015), o segundo caso não ocorre para entradas válidas
        (ver scripts/testes_motor.py).
        """
        if self.system is None:
            raise RuntimeError("O sistema fuzzy ainda não foi construído. Chame `build_system` primeiro.")
        motivo = self._validar_entrada(umidade, inclinacao, dano)
        if motivo is not None:
            return self._registrar_fallback(umidade, inclinacao, dano, motivo), {}, motivo

        sim = ctrl.ControlSystemSimulation(self.system)
        sim.input["umidade"] = float(umidade)
        sim.input["inclinacao"] = float(inclinacao)
        sim.input["dano"] = float(dano)
        try:
            sim.compute()
        except (ValueError, AssertionError) as exc:  # scikit-fuzzy sem saída
            motivo = f"falha no cálculo ({exc})"
            return self._registrar_fallback(umidade, inclinacao, dano, motivo), {}, motivo

        forcas: Dict[str, float] = {}
        for idx, rule in enumerate(self.system.rules):
            forca = float(rule.antecedent.membership_value[sim])
            if forca > 0.0:
                rid = self._rule_labels[idx] if idx < len(self._rule_labels) else f"regra_{idx + 1}"
                forcas[rid] = forca

        if not forcas or "risco" not in sim.output:
            motivo = "nenhuma regra disparou"
            return self._registrar_fallback(umidade, inclinacao, dano, motivo), forcas, motivo

        return float(sim.output["risco"]), forcas, None

    def simulate(
        self,
        umidade: float,
        inclinacao: float,
        dano: float,
    ) -> float:
        """
        Executa uma simulação puntual e retorna o valor crisp do risco.

        Parameters
        ----------
        umidade : float
            Valor normalizado da umidade do solo (0-1).
        inclinacao : float
            Valor binário da inclinação (0 = NORMAL, 1 = INCLINADO).
        dano : float
            Evidência de dano proveniente da CNN (0-1).

        Returns
        -------
        float
            Índice de risco crisp (0-1). Se a entrada for inválida, devolve o
            fallback (0,75) e registra a chamada em `fallback_registro` (D016).
        """
        risco, _, _ = self._inferir(umidade, inclinacao, dano)
        return risco

    def simulate_with_fallback(
        self,
        umidade: float,
        inclinacao: float,
        dano: float,
        fallback_risk: float = FALLBACK_RISCO,
    ) -> Tuple[float, str, bool]:
        """
        Simula e informa se o fallback (D016) foi usado.

        O fallback é detectado de verdade (entrada inválida ou nenhuma regra
        disparada), e não mais pela heurística "risco == 0".

        Returns
        -------
        tuple
            (risco_crisp, classe_linguistica, fallback_usado)
        """
        risco, _, motivo = self._inferir(umidade, inclinacao, dano)
        fallback_used = motivo is not None
        if fallback_used:
            risco = fallback_risk
        return risco, self.classify_risk(risco), fallback_used

    def simulate_grid(
        self,
        umidade_range: Tuple[float, float, float],
        inclinacao_range: Tuple[float, float, float],
        dano_fixed: float,
    ) -> pd.DataFrame:
        """Executa simulação em grade para análise de sensibilidade."""
        if self.system is None:
            raise RuntimeError("Sistema não construído. Chame `build_system` primeiro.")

        records = []
        for u in np.arange(umidade_range[0], umidade_range[1] + umidade_range[2], umidade_range[2]):
            for i in np.arange(inclinacao_range[0], inclinacao_range[1] + inclinacao_range[2], inclinacao_range[2]):
                r = self.simulate(umidade=u, inclinacao=i, dano=dano_fixed)
                records.append({"umidade": round(u, 2), "inclinacao": round(i, 2), "risco_crisp": r})

        return pd.DataFrame(records)

    def _simulate_single_with_details(
        self,
        umidade: float,
        inclinacao: float,
        dano: float,
    ) -> dict:
        """
        Simulação puntual com detalhes: risco, regras ativadas (força > 0) com a
        força de disparo, graus de pertinência das entradas e da saída e uso do
        fallback (D016).
        """
        risco_val, forcas, motivo = self._inferir(umidade, inclinacao, dano)

        # Graus de pertinência das entradas
        input_mf = {}
        if motivo is None or motivo == "nenhuma regra disparou":
            for var_name, var_val in [("umidade", umidade), ("inclinacao", inclinacao), ("dano", dano)]:
                var_obj = getattr(self, var_name)
                for term in var_obj.terms:
                    mf_val = fuzz.interp_membership(var_obj.universe, var_obj[term].mf, float(var_val))
                    input_mf[f"{var_name}_{term}"] = float(mf_val)

        # Graus de pertinência da saída
        output_mf = {}
        for term in self.risco.terms:
            mf_val = fuzz.interp_membership(self.risco.universe, self.risco[term].mf, risco_val)
            output_mf[f"risco_{term}"] = float(mf_val)

        # Regras ativadas: só as com força > 0, na ordem da base (D014)
        activated_rules = [rid for rid in self._rule_labels if rid in forcas]

        return {
            "risco_crisp": float(risco_val),
            "output_mf_degrees": output_mf,
            "activated_rules": activated_rules,
            "rule_firing_strengths": {rid: round(forcas[rid], 6) for rid in activated_rules},
            "input_mf_degrees": input_mf,
            "fallback_usado": motivo is not None,
            "fallback_motivo": motivo or "",
        }

    def simulate_from_csv(
        self,
        sensor_csv: Union[str, pathlib.Path],
        cnn_csv: Optional[Union[str, pathlib.Path]] = None,
        umidade_col: Optional[str] = None,
        inclinacao_col: Optional[str] = None,
        simulate_cnn: bool = True,
        cnn_sim_params: Optional[dict] = None,
        is_sigmoid_intact: bool = True,
        progress_bar: bool = True,
        auto_align: bool = False,
        align_seed: int = 42,
        use_fallback: bool = False,
        fallback_risk: float = 0.75,
    ) -> pd.DataFrame:
        """
        Pipeline completo: carrega sensores + CNN → simula → retorna DataFrame detalhado.
        """
        sensor_df = self.load_sensor_data(sensor_csv, umidade_col, inclinacao_col)
        n_samples = len(sensor_df)

        if cnn_csv:
            dano_vals = self.load_cnn_output(cnn_csv, is_sigmoid_intact=is_sigmoid_intact)
            if len(dano_vals) != n_samples:
                if auto_align:
                    rng = np.random.default_rng(align_seed)
                    dano_vals = rng.choice(dano_vals, size=n_samples, replace=True)
                else:
                    raise ValueError(
                        f"CNN CSV tem {len(dano_vals)} linhas, sensor CSV tem {n_samples}. "
                        f"Use auto_align=True para reamostrar automaticamente."
                    )
        elif simulate_cnn:
            cnn_params = cnn_sim_params or {}
            dano_vals = self.generate_simulated_cnn_output(
                n_samples, 
                umidade_values=sensor_df["umidade"].values,
                **cnn_params
            )
        else:
            raise ValueError("Forneça cnn_csv ou defina simulate_cnn=True")

        records = []
        iterator = range(n_samples)
        if progress_bar:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="Simulando", unit="amostra")
            except ImportError:
                pass

        for idx in iterator:
            row = sensor_df.iloc[idx]
            detalhes = self._simulate_single_with_details(
                row["umidade"], row["inclinacao"], dano_vals[idx]
            )

            # Fallback (D016): só proteção; já aplicado e registrado em _inferir().
            # Os parâmetros use_fallback e fallback_risk ficam por compatibilidade.
            risco_val = detalhes["risco_crisp"]
            fallback_used = detalhes["fallback_usado"]

            classe = self.classify_risk(risco_val)

            record = {
                "umidade": row["umidade"],
                "inclinacao": row["inclinacao"],
                "dano": dano_vals[idx],
                "risco_crisp": risco_val,
                "risco_classe": classe,
                "fallback_usado": fallback_used,
                "n_regras_ativadas": len(detalhes["activated_rules"]),
            }
            for k, v in detalhes["output_mf_degrees"].items():
                record[k] = v

            record["activated_rules"] = ";".join(detalhes["activated_rules"])
            record["rule_firing_strengths"] = json.dumps(detalhes["rule_firing_strengths"])
            record["input_mf_degrees"] = json.dumps(detalhes["input_mf_degrees"])

            if "timestamp" in row:
                record["timestamp"] = row["timestamp"]

            records.append(record)

        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    def plot_memberships(self) -> None:
        """Plota as funções de pertinência de todas as variáveis."""
        if any(v is None for v in [self.umidade, self.inclinacao, self.dano, self.risco]):
            raise RuntimeError("Construa o sistema antes de plotar as funções de pertinência.")

        n_vars = 3 if self.use_t08 else 4  # T08 não mostra inclinação (binária)
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        axs = axs.ravel()

        variables = [
            ("Umidade do solo", self.umidade),
            ("Dano (CNN)", self.dano),
            ("Risco geotécnico", self.risco),
        ]
        if not self.use_t08:
            variables.insert(1, ("Inclinação do talude", self.inclinacao))

        for ax, (title, var) in zip(axs, variables):
            for label in var.terms:
                ax.plot(var.universe, var[label].mf, label=label)
            ax.set_title(title)
            ax.set_xlabel("Valor normalizado")
            ax.set_ylabel("Pertinência")
            ax.legend()
            ax.grid(True)

        # Hide unused subplot if T08
        if self.use_t08:
            axs[3].set_visible(False)

        plt.tight_layout()
        plt.show()

    def plot_output_surface(
        self,
        fixed_var: str = "dano",
        fixed_value: float = 0.5,
        resolution: int = 50,
    ) -> None:
        """Plota a superfície de saída (risco) em função de duas entradas."""
        if self.simulation is None:
            raise RuntimeError("Construa o sistema antes de gerar a superfície.")

        all_vars = ["umidade", "inclinacao", "dano"]
        if fixed_var not in all_vars:
            raise ValueError(f"fixed_var deve ser um de {all_vars}")
        var_x, var_y = [v for v in all_vars if v != fixed_var]

        x_vals = np.linspace(0, 1, resolution)
        y_vals = np.linspace(0, 1, resolution)
        X, Y = np.meshgrid(x_vals, y_vals)
        Z = np.zeros_like(X)

        for i in range(resolution):
            for j in range(resolution):
                inputs = {var_x: X[i, j], var_y: Y[i, j], fixed_var: fixed_value}
                self.simulation.input.update(inputs)
                self.simulation.compute()
                Z[i, j] = self.simulation.output["risco"]

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.9)
        ax.set_xlabel(var_x.capitalize())
        ax.set_ylabel(var_y.capitalize())
        ax.set_zlabel("Risco")
        ax.set_title(f"Superfície de saída - {fixed_var.capitalize()} fixo = {fixed_value:.2f}")
        fig.colorbar(surf, shrink=0.5, aspect=10, label="Risco")
        plt.show()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_simulation_to_csv(
        self, df: pd.DataFrame, output_path: Union[str, pathlib.Path]
    ) -> None:
        path = pathlib.Path(output_path)
        df.to_csv(path, index=False)
        print(f"Resultados exportados para: {path}")

    def export_membership_params_latex(
        self,
        output_path: Union[str, pathlib.Path],
        language: str = "pt"
    ) -> str:
        """Gera tabela LaTeX com parâmetros das funções de pertinência."""
        labels = {
            "pt": {"low": "Baixo", "medium": "Médio", "high": "Alto", "terms": "Termo"},
            "en": {"low": "Low", "medium": "Medium", "high": "High", "terms": "Term"},
        }
        L = labels.get(language, labels["pt"])

        # Usa parâmetros T08 se use_t08, senão legacy
        params_map = self._params_map

        latex = "\\begin{table}[htbp]\n\\centering\n\\caption{Parâmetros das funções de pertinência}\n"
        latex += "\\begin{tabular}{l l l l l l}\n\\toprule\n"
        latex += f"Variável & {L['terms']} & Forma & a & b & c & d \\\\\n\\midrule\n"

        for var_name, params in [
            ("Umidade", params_map["umidade"]),
            ("Dano CNN", params_map["dano"]),
            ("Risco", params_map["risco"]),
        ]:
            for term, shapes in params.items():
                for shape_type in ["trapezoidal", "triangular"]:
                    if shape_type in shapes:
                        params_shape = shapes[shape_type]
                        if len(params_shape) == 3:
                            a, b, c = params_shape
                            latex += f"{var_name} & {term} & {shape_type.capitalize()} & {a:.3f} & {b:.3f} & {c:.3f} & - \\\\\n"
                        else:
                            a, b, c, d = params_shape
                            latex += f"{var_name} & {term} & {shape_type.capitalize()} & {a:.3f} & {b:.3f} & {c:.3f} & {d:.3f} \\\\\n"

        latex += "\\bottomrule\n\\end{tabular}\n\\end{table}"

        path = pathlib.Path(output_path)
        path.write_text(latex)
        return latex

    def export_rule_base_latex(
        self,
        output_path: Union[str, pathlib.Path],
        language: str = "pt"
    ) -> str:
        """Gera tabela LaTeX com base de regras fuzzy (Apêndice A do TCC)."""
        nomes = {"baixo": "Baixa", "medio": "Média", "alto": "Alta", "alta": "Alta", "baixa": "Baixa"}
        nomes_d = {"baixo": "Baixo", "medio": "Médio", "alto": "Alto"}
        nomes_r = {"baixo": "Baixo", "moderado": "Moderado", "alto": "Alto", "critico": "Crítico"}
        rules_data = [
            (rid, nomes[u], nomes[i], nomes_d[d], nomes_r[r], "")
            for rid, u, i, d, r in REGRAS_D014
        ]

        latex = "\\begin{table}[htbp]\n\\centering\n\\caption{Base de regras fuzzy (Apêndice A do TCC)}\n"
        latex += "\\begin{tabular}{l c c c c l}\n\\toprule\n"
        latex += "Regra & Umidade & Inclinação & Dano & Risco & Justificativa \\\\\n\\midrule\n"

        for rule in rules_data:
            latex += f"{rule[0]} & {rule[1]} & {rule[2]} & {rule[3]} & {rule[4]} & {rule[5]} \\\\\n"

        latex += "\\bottomrule\n\\end{tabular}\n\\end{table}"

        path = pathlib.Path(output_path)
        path.write_text(latex)
        return latex

    def generate_methodology_report(
        self,
        output_path: Union[str, pathlib.Path],
        df_results: Optional[pd.DataFrame] = None,
    ) -> str:
        """Gera relatório de metodologia em Markdown detalhado e didático."""
        report = ["# Metodologia do Sistema Fuzzy Geotech\n"]
        report.append("## Visão Geral\n\n")
        report.append("Este sistema implementa um modelo fuzzy tipo Mamdani para avaliação de risco ")
        report.append("geotécnico de taludes, integrando dados de sensores IoT e classificação de imagens via CNN.\n\n")

        report.append("### Fluxo de Processamento\n\n")
        report.append("1. **Entrada**: Valores de umidade, inclinação e evidência de dano\n")
        report.append("2. **Fuzzificação**: Cada valor é convertido em graus de pertinência nos conjuntos fuzzy\n")
        report.append("3. **Inferência**: Regras fuzzy combinam os graus de pertinência (operador AND = mínimo)\n")
        report.append("4. **Agregação**: Saídas das regras combinadas por máximo\n")
        report.append("5. **Defuzzificação**: Centroide produz valor crisp de risco (0-1)\n\n")

        report.append("---\n\n")

        # Parâmetros das MFs
        report.append("## 1. Funções de Pertinência (Membership Functions) — Configuração T08\n\n")
        report.append("A configuração T08 adotada no TCC utiliza:\n\n")
        report.append("- **Umidade**: triangular (partição uniforme em terços com sobreposição)\n")
        report.append("- **Dano**: trapezoidal (adequado à distribuição bimodal da CNN)\n")
        report.append("- **Risco**: triangular (interpretabilidade)\n")
        report.append("- **Inclinação**: binária (0=NORMAL, 1=INCLINADO), sem MF\n\n")

        report.append("### Parâmetros T08 (Apêndice B do TCC)\n\n")

        for var_name, params_map in [
            ("Umidade do Solo", UMIDADE_MF_PARAMS_T08),
            ("Evidência de Dano (CNN)", DANO_MF_PARAMS_T08),
            ("Índice de Risco", RISCO_MF_PARAMS_T08),
        ]:
            report.append(f"#### {var_name}\n\n")
            for term, shapes in params_map.items():
                for shape_type, params in shapes.items():
                    if len(params) == 4:
                        a, b, c, d = params
                        report.append(f"- **{term} ({shape_type}, 4 pontos)**: [a={a:.2f}, b={b:.2f}, c={c:.2f}, d={d:.2f}]\n")
                    else:
                        a, b, c = params
                        report.append(f"- **{term} (triangular)**: [a={a:.2f}, b={b:.2f}, c={c:.2f}]\n")
            report.append("\n")

        # Cruzamentos para classificação crisp
        if self.use_t08:
            report.append("### Cruzamentos das MFs de Risco (Classificação Crisp)\n\n")
            report.append("Os limites entre classes linguísticas são derivados dos cruzamentos das MFs adjacentes:\n\n")
            report.append(f"- **Baixo / Moderado**: R = {RISCO_CROSSOVERS_T08['baixo_moderado']:.3f}\n")
            report.append(f"- **Moderado / Alto**: R = {RISCO_CROSSOVERS_T08['moderado_alto']:.3f}\n")
            report.append(f"- **Alto / Crítico**: R = {RISCO_CROSSOVERS_T08['alto_critico']:.3f}\n\n")
            report.append("Resultando em intervalos disjuntos:\n\n")
            report.append(f"- **Baixo**: R ∈ [0, {RISCO_CROSSOVERS_T08['baixo_moderado']:.3f})\n")
            report.append(f"- **Moderado**: R ∈ [{RISCO_CROSSOVERS_T08['baixo_moderado']:.3f}, {RISCO_CROSSOVERS_T08['moderado_alto']:.3f})\n")
            report.append(f"- **Alto**: R ∈ [{RISCO_CROSSOVERS_T08['moderado_alto']:.3f}, {RISCO_CROSSOVERS_T08['alto_critico']:.3f})\n")
            report.append(f"- **Crítico**: R ∈ [{RISCO_CROSSOVERS_T08['alto_critico']:.3f}, 1,0]\n\n")

        report.append("---\n\n")

        # Regras
        report.append("## 2. Base de Regras Fuzzy (Apêndice A do TCC)\n\n")
        report.append("As 18 regras SE-ENTÃO formuladas pelo autor (D014, uma por combinação):\n\n")
        nomes = {"baixo": "BAIXA", "medio": "MÉDIA", "alto": "ALTA", "alta": "ALTA", "baixa": "BAIXA"}
        nomes_d = {"baixo": "BAIXO", "medio": "MÉDIO", "alto": "ALTO"}
        nomes_r = {"baixo": "BAIXO", "moderado": "MODERADO", "alto": "ALTO", "critico": "CRÍTICO"}
        for rid, u, i, d, r in REGRAS_D014:
            report.append(
                f"- **{rid}**: Umidade {nomes[u]} + Inclinação {nomes[i]} + Dano {nomes_d[d]} → Risco {nomes_r[r]}\n"
            )
        report.append("\n**Nota**: A1 foi fundida em C2 (mesmo antecedente); o ID A1 ficou vago. ")
        report.append("Com a base completa, toda entrada válida ativa pelo menos uma regra. ")
        report.append("O fallback (risco 0,75) fica só como proteção contra entrada inválida (D016).\n\n")

        report.append("---\n\n")

        # Simulação do dano
        report.append("## 3. Simulação da Evidência de Dano (CNN)\n\n")
        report.append("A variável de dano visual $D$ provém do classificador binário CNN proposto ")
        report.append("por Araujo et al. (2024) [PeerJ Comput. Sci. 10:e2052], que classifica ")
        report.append("imagens de taludes em **damage** (dano aparente) e **intact** (superfície íntegra). ")
        report.append("A saída da sigmoide do modelo representa $p_{\\textit{intact}}$ ")
        report.append("(probabilidade de íntegro); portanto, a evidência de dano usada no ")
        report.append("sistema fuzzy é $D = 1 - p_{\\textit{intact}}$. ")
        report.append("O modelo foi avaliado no conjunto de teste (85 imagens) com acurácia de 98,82\\% ")
        report.append("e AUC $\\approx$ 0,997. ")
        report.append("A distribuição empírica é bimodal: taludes danificados produzem $D$ entre 0,52 e 0,98 ")
        report.append("(média 0,79), enquanto taludes íntegros produzem $D$ entre 0,02 e 0,66 (média 0,18).\n\n")

        report.append("### 3.1 Modo `scenario_based` (correlacionado com umidade)\n\n")
        report.append("| Faixa de Umidade | Distribuição Beta | Interpretação |\n")
        report.append("|------------------|---------------------|---------------|\n")
        report.append("| < 0.5 (baixa)    | Beta(2, 8)          | Solo seco → poucas falhas visuais |\n")
        report.append("| 0.5 - 0.75       | Beta(5, 3)          | Solo úmido → dano moderado |\n")
        report.append("| ≥ 0.75 (alta)    | Beta(8, 2)          | Solo muito úmido → muitas falhas visuais |\n\n")

        report.append("### 3.2 Modo `cnn_like` (imita o classificador real) — RECOMENDADO\n\n")
        report.append("Gera distribuição bimodal sem correlação com umidade, ")
        report.append("replicando o comportamento observado no classificador de ")
        report.append("Araujo et al. (2024):\n\n")
        report.append("| Classe simulada | Distribuição Beta | Faixa típica de $D$ |\n")
        report.append("|-----------------|---------------------|----------------------|\n")
        report.append("| Intacto (50\\%)   | Beta(2, 8)          | $D \\lesssim 0,3$   |\n")
        report.append("| Dano (50\\%)      | Beta(8, 2)          | $D \\gtrsim 0,7$    |\n\n")

        report.append("---\n\n")

        # Inferência e defuzzificação
        report.append("## 4. Inferência e Defuzzificação\n\n")
        report.append("Mecanismo de inferência Mamdani:\n\n")
        report.append("- Operador **AND**: mínimo entre graus de pertinência das premissas\n")
        report.append("- Agregação: máximo sobre o universo de $R$\n")
        report.append("- Defuzzificação: **centroide** (produz superfície suave, variações graduais)\n\n")
        report.append("A escolha do centroide, em vez de MOM ou bisector, decorre da natureza contínua ")
        report.append("da variável de risco e da necessidade de resposta suave a variações graduais dos sensores.\n\n")

        report.append("---\n\n")

        # Estatísticas se houver resultados
        if df_results is not None and len(df_results) > 0:
            report.append("## 5. Estatísticas dos Resultados\n\n")
            report.append(f"Foram processadas **{len(df_results)}** amostras:\n\n")

            if "risco_crisp" in df_results:
                mean_val = df_results['risco_crisp'].mean()
                std_val = df_results['risco_crisp'].std()
                min_val = df_results['risco_crisp'].min()
                max_val = df_results['risco_crisp'].max()
                report.append(f"- **Média do risco**: {mean_val:.4f}\n")
                report.append(f"- **Desvio padrão**: {std_val:.4f}\n")
                report.append(f"- **Valor mínimo**: {min_val:.4f}\n")
                report.append(f"- **Valor máximo**: {max_val:.4f}\n\n")

            if "risco_classe" in df_results:
                report.append("### Distribuição das Classes de Risco\n\n")
                class_counts = df_results['risco_classe'].value_counts()
                for classe in ["baixo", "moderado", "alto", "critico"]:
                    if classe in class_counts:
                        pct = class_counts[classe] / len(df_results) * 100
                        report.append(f"- **{classe.capitalize()}**: {class_counts[classe]} ({pct:.1f}\\%)\n")
                report.append("\n")

            report.append("### Distribuição dos Inputs\n\n")
            for col in ["umidade", "inclinacao", "dano"]:
                if col in df_results:
                    report.append(f"**{col.capitalize()}**: média={df_results[col].mean():.3f}, ")
                    report.append(f"min={df_results[col].min():.3f}, max={df_results[col].max():.3f}\n")

        report.append("\n---\n\n")
        report.append("*Relatório gerado automaticamente pelo módulo fuzzy_geotech (configuração T08 do TCC)*\n")

        path = pathlib.Path(output_path)
        path.write_text("".join(report), encoding='utf-8')
        return "".join(report)

    def generate_summary_report(
        self,
        df_results: pd.DataFrame,
        output_path: Union[str, pathlib.Path],
        scenario_name: str = "Cenário de Monitoramento",
    ) -> str:
        """Gera resumo executivo dos resultados em Markdown."""
        if len(df_results) == 0:
            return ""

        initial_risk = df_results['risco_crisp'].iloc[0]
        final_risk = df_results['risco_crisp'].iloc[-1]
        max_risk = df_results['risco_crisp'].max()
        min_risk = df_results['risco_crisp'].min()

        inclinado_count = (df_results['inclinacao'] == 1.0).sum()
        total_samples = len(df_results)

        if final_risk < self.get_risk_class_bounds()["moderado"][0]:
            risk_level = "BAIXO"
            risk_interpretation = "condições estáveis"
        elif final_risk < self.get_risk_class_bounds()["alto"][0]:
            risk_level = "MODERADO"
            risk_interpretation = "atenção necessária"
        elif final_risk < self.get_risk_class_bounds()["critico"][0]:
            risk_level = "ALTO"
            risk_interpretation = "intervenção próxima"
        else:
            risk_level = "CRÍTICO"
            risk_interpretation = "intervenção imediata"

        report = [
            f"# Resumo do Cenário: {scenario_name}\n\n",
            "## Visão Geral\n\n",
            f"- **Total de medições**: {total_samples}\n",
            f"- **Medições com inclinação anormal**: {inclinado_count} ({inclinado_count/total_samples*100:.1f}%)\n\n",
            "## Evolução do Risco\n\n",
            f"| Métrica | Valor |\n",
            f"|---------|-------|\n",
            f"| Risco inicial | {initial_risk:.4f} |\n",
            f"| Risco final | {final_risk:.4f} |\n",
            f"| Risco máximo | {max_risk:.4f} |\n",
            f"| Risco mínimo | {min_risk:.4f} |\n",
            f"| Variação (final - inicial) | {final_risk - initial_risk:+.4f} |\n\n",
            "## Classificação Final\n\n",
            f"**Risco classificado como: {risk_level}**\n\n",
            f"*Interpretação*: {risk_interpretation}\n\n",
            "### Distribuição dos Inputs\n\n",
            f"| Variável | Mín | Média | Máx |\n",
            f"|----------|-----|-------|-----|\n",
        ]

        for col in ["umidade", "inclinacao", "dano"]:
            if col in df_results:
                report.append(
                    f"| {col.capitalize()} | {df_results[col].min():.3f} | "
                    f"{df_results[col].mean():.3f} | {df_results[col].max():.3f} |\n"
                )

        report.append("\n---\n\n")
        report.append("*Este relatório mostra a evolução temporal do risco no mesmo talude.*\n")

        path = pathlib.Path(output_path)
        path.write_text("".join(report), encoding='utf-8')
        return "".join(report)

    def export_simulation_results(
        self,
        df_results: pd.DataFrame,
        output_csv: Union[str, pathlib.Path],
        output_latex: Optional[Union[str, pathlib.Path]] = None,
    ) -> None:
        """Exporta resultados detalhados para CSV e LaTeX (opcional)."""
        path_csv = pathlib.Path(output_csv)
        df_results.to_csv(path_csv, index=False)
        print(f"Resultados CSV: {path_csv}")

        if output_latex:
            # Gera tabela LaTeX resumida
            pass

    @staticmethod
    def _read_fuzzy_config(csv_path: Union[str, pathlib.Path]) -> pd.DataFrame:
        path = pathlib.Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")
        return pd.read_csv(path)


# ----------------------------------------------------------------------
# Exemplo de uso
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Configuração T08 (padrão do TCC)
    fg = FuzzyGeotech()
    fg.load_t08_config()
    fg.build_system()

    # Exemplo canônico do TCC: U=0.72, I=0, D=0.68 → R≈0.577 (Alto)
    risco = fg.simulate(umidade=0.72, inclinacao=0.0, dano=0.68)
    classe = fg.classify_risk(risco)
    print(f"Exemplo canônico: U=0.72, I=0, D=0.68")
    print(f"  Risco crisp: {risco:.3f}")
    print(f"  Classe: {classe}")

    # Teste com inclinação alta
    risco2 = fg.simulate(umidade=0.74, inclinacao=1.0, dano=0.294)
    classe2 = fg.classify_risk(risco2)
    print(f"\nCenário C do TCC: U=0.74, I=1, D=0.294")
    print(f"  Risco crisp: {risco2:.3f}")
    print(f"  Classe: {classe2}")

    # Plot das MFs
    # fg.plot_memberships()