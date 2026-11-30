#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
api.py — Interface FastAPI para inferência fuzzy Mamdani (configuração T08).

Endpoints
---------
GET  /        → serve frontend.html
GET  /health  → verificação de disponibilidade
POST /infer   → risco crisp, classe linguística e rastro das 4 etapas

Execução (na raiz deste repositório), porta padrão 8070:
    uvicorn api:app --reload --port 8070

A porta pode ser trocada em tempo de execução:
    PORT=9100 python api.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import skfuzzy as fuzz
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field

# O motor é procurado em motor/ ou, neste repositório, ao lado, em ../fuzzy_geotech/.
BASE_DIR = Path(__file__).resolve().parent
ENGINE_CANDIDATES = (BASE_DIR / "motor", BASE_DIR.parent / "fuzzy_geotech")
ENGINE_DIR = next(
    (caminho for caminho in ENGINE_CANDIDATES if (caminho / "fuzzy_geotech.py").is_file()),
    ENGINE_CANDIDATES[0],
)
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from skfuzzy.control.controlsystem import CrispValueCalculator  # noqa: E402
from fuzzy_geotech import FuzzyGeotech  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fuzzy_geotech.api")

CLASSES = ("baixo", "moderado", "alto", "critico")
# Ordem da base de regras em FuzzyGeotech.build_system(): 14 regras (sem fallback).
RULE_LABELS = (
    "C1", "C2", "C3",
    "A1", "A2", "A3", "A4",
    "M1", "M2", "M3", "M4",
    "B1", "B2", "B3",
)

# ──────────────────────────────────────────────────────────────
# Sistema fuzzy T08 — construído uma única vez na inicialização
# ──────────────────────────────────────────────────────────────
fg = FuzzyGeotech()
fg.load_membership_functions(
    shape_dict={
        "umidade": "triangular",
        "dano": "trapezoidal",
        "risco": "triangular",
    }
)
fg.build_system()


# ──────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────
class InferRequest(BaseModel):
    umidade: float = Field(..., ge=0.0, le=1.0, description="Umidade normalizada [0,1]")
    inclinacao: int = Field(..., ge=0, le=1, description="0=NORMAL/baixa, 1=INCLINADO/alta")
    dano: float = Field(..., ge=0.0, le=1.0, description="Evidência de dano da CNN [0,1]")


class RuleActivation(BaseModel):
    id: str = Field(..., description="Identificador da regra, ex.: R6")
    rotulo: str = Field(..., description="Rótulo da base, ex.: A3")
    forca: float = Field(..., description="Força de disparo (min das premissas)")
    consequente: str = Field(..., description="Classe de risco do consequente")


class RegraCompleta(BaseModel):
    id: str = Field(..., description="Identificador, ex.: R1")
    rotulo: str = Field(..., description="Rótulo, ex.: C1")
    descricao: str = Field(..., description="Descrição em linguagem natural")
    premissas: List[str] = Field(..., description="Lista das condições da regra")
    consequente: str = Field(..., description="Classe de risco resultante")
    classe_risco: str = Field(..., description="Baixo, Moderado, Alto ou Crítico")


class RegrasResponse(BaseModel):
    regras: List[RegraCompleta]


class CurvaTermo(BaseModel):
    termo: str = Field(..., description="Nome do termo linguístico, ex.: alto")
    mu: List[float] = Field(..., description="Grau de pertinência em cada ponto do universo")


class GraficoEntrada(BaseModel):
    variavel: str
    rotulo: str
    universo: List[float]
    entrada: float
    curvas: List[CurvaTermo]


class GraficoRisco(BaseModel):
    universo: List[float]
    curvas: List[CurvaTermo] = Field(..., description="Funções de pertinência originais das classes")
    recortadas: List[CurvaTermo] = Field(..., description="Consequentes truncados pela força de disparo")
    agregada: List[float] = Field(..., description="Máximo das consequentes truncadas")
    centroide: float


class Graficos(BaseModel):
    entradas: List[GraficoEntrada]
    risco: GraficoRisco


class InferResponse(BaseModel):
    risco_crisp: float
    classe: str
    fuzzificacao: Dict[str, float]
    regras_ativadas: List[RuleActivation]
    agregacao: Dict[str, float]
    defuzzificacao: Dict[str, float]
    graficos: Graficos


class HealthResponse(BaseModel):
    status: str
    service: str = "fuzzy-geotech"
    config: str = "T08"
    version: str = "1.0.0"


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def _classificar_risco(risco: float) -> str:
    # Cortes fixos de projeto, próximos aos cruzamentos das MFs T08 (iguais a FuzzyGeotech.classify_risk)
    if risco < 0.225:
        return "Baixo"
    if risco < 0.525:
        return "Moderado"
    if risco < 0.775:
        return "Alto"
    return "Crítico"


def _curvas(variavel) -> List[CurvaTermo]:
    """Lê as funções de pertinência do próprio motor, sem redefinir parâmetros."""
    return [
        CurvaTermo(termo=termo, mu=[round(float(v), 3) for v in variavel[termo].mf])
        for termo in variavel.terms
    ]


def _montar_graficos(umidade: float, dano: float, sim, risco: float) -> Graficos:
    """
    Serializa as MFs para o frontend desenhar as curvas.

    A agregação vem do próprio scikit-fuzzy (CrispValueCalculator), que amplia
    o universo de R com os pontos de corte de cada consequente. Assim a curva
    desenhada é a mesma usada no centroide do motor, sem reconstrução paralela.
    """
    universo_risco, agregada, recortes = CrispValueCalculator(fg.risco, sim).find_memberships()
    universo = [round(float(v), 3) for v in universo_risco]

    # As MFs originais são reamostradas no universo ampliado (interpolação
    # linear exata, pois as funções da T08 são triangulares/trapezoidais).
    curvas_risco = [
        CurvaTermo(
            termo=termo,
            mu=[
                round(float(fuzz.interp_membership(fg.risco.universe, fg.risco[termo].mf, x)), 3)
                for x in universo_risco
            ],
        )
        for termo in fg.risco.terms
    ]
    recortadas = [
        CurvaTermo(termo=termo, mu=[round(float(v), 3) for v in mu])
        for termo, mu in recortes.items()
    ]

    soma = float(np.sum(agregada))
    # Mesma rotina de defuzzificação usada pelo scikit-fuzzy (centroide exato
    # por áreas trapezoidais, não média ponderada discreta).
    centroide = float(fuzz.defuzz(universo_risco, agregada, "centroid")) if soma else 0.0
    if abs(centroide - risco) > 1e-6:
        logger.warning(
            "Centroide da curva agregada (%.6f) difere do motor (%.6f)", centroide, risco
        )

    return Graficos(
        entradas=[
            GraficoEntrada(
                variavel="umidade",
                rotulo="U",
                universo=[round(float(v), 2) for v in fg.umidade.universe],
                entrada=float(umidade),
                curvas=_curvas(fg.umidade),
            ),
            GraficoEntrada(
                variavel="dano",
                rotulo="D",
                universo=[round(float(v), 2) for v in fg.dano.universe],
                entrada=float(dano),
                curvas=_curvas(fg.dano),
            ),
        ],
        risco=GraficoRisco(
            universo=universo,
            curvas=curvas_risco,
            recortadas=recortadas,
            agregada=[round(float(v), 3) for v in agregada],
            centroide=round(centroide, 4),
        ),
    )


def _trace_regras(umidade: float, inclinacao: float, dano: float) -> tuple[List[RuleActivation], Dict[str, float], object, bool]:
    """
    Lê as forças de disparo do simulador do próprio motor fuzzy.

    A agregação Mamdani por máximo equivale, por classe de saída, ao maior
    grau de disparo entre as regras com aquele consequente. O simulador é
    devolvido para que a agregação gráfica use os mesmos cortes.

    Retorna:
        - ativadas: lista de regras que dispararam
        - agregacao: máximo por consequente
        - sim: simulador usado
        - alguma_regra: True se pelo menos uma regra disparou
    """
    # Simulador novo por requisição: evita reaproveitar graus de premissas
    # de uma chamada anterior (o cache do scikit-fuzzy restaura só a saída).
    sim = type(fg.simulation)(fg.system)
    sim.input["umidade"] = umidade
    sim.input["inclinacao"] = inclinacao
    sim.input["dano"] = dano
    sim.compute()

    ativadas: List[RuleActivation] = []
    agregacao = {f"risco_{classe}": 0.0 for classe in CLASSES}
    alguma_regra = False

    for indice, regra in enumerate(fg.system.rules):
        forca = float(regra.antecedent.membership_value[sim])
        if forca <= 1e-9:
            continue

        alguma_regra = True
        consequente = str(regra.consequent[0].term.label)
        ativadas.append(
            RuleActivation(
                id=f"R{indice + 1}",
                rotulo=RULE_LABELS[indice] if indice < len(RULE_LABELS) else f"R{indice + 1}",
                forca=round(forca, 4),
                consequente=consequente,
            )
        )
        chave = f"risco_{consequente}"
        if chave in agregacao:
            agregacao[chave] = max(agregacao[chave], round(forca, 4))

    ativadas.sort(key=lambda regra: regra.forca, reverse=True)
    return ativadas, agregacao, sim, alguma_regra


def _todas_regras() -> List[RegraCompleta]:
    """
    Constrói a lista completa de regras com descrições em linguagem natural.
    """
    # Mapeia rótulo da base para descrição legível
    descricoes = {
        "C1": ("Se a umidade é ALTA e a inclinação é ALTA e o dano é ALTO, então o risco é CRÍTICO.",
               ["Umidade ALTA", "Inclinação ALTA", "Dano ALTO"], "crítico", "Crítico"),
        "C2": ("Se a umidade é ALTA e o dano é ALTO e a inclinação é BAIXA, então o risco é CRÍTICO.",
               ["Umidade ALTA", "Dano ALTO", "Inclinação BAIXA"], "crítico", "Crítico"),
        "C3": ("Se a umidade é ALTA e a inclinação é ALTA e o dano é MÉDIO, então o risco é CRÍTICO.",
               ["Umidade ALTA", "Inclinação ALTA", "Dano MÉDIO"], "crítico", "Crítico"),
        "A1": ("Se a umidade é ALTA e o dano é ALTO e a inclinação é BAIXA, então o risco é ALTO.",
               ["Umidade ALTA", "Dano ALTO", "Inclinação BAIXA"], "alto", "Alto"),
        "A2": ("Se a umidade é MÉDIA e a inclinação é ALTA e o dano é ALTO, então o risco é ALTO.",
               ["Umidade MÉDIA", "Inclinação ALTA", "Dano ALTO"], "alto", "Alto"),
        "A3": ("Se a umidade é ALTA e o dano é MÉDIO e a inclinação é BAIXA, então o risco é ALTO.",
               ["Umidade ALTA", "Dano MÉDIO", "Inclinação BAIXA"], "alto", "Alto"),
        "A4": ("Se a umidade é MÉDIA e o dano é MÉDIO e a inclinação é ALTA, então o risco é ALTO.",
               ["Umidade MÉDIA", "Dano MÉDIO", "Inclinação ALTA"], "alto", "Alto"),
        "M1": ("Se a umidade é MÉDIA e o dano é MÉDIO e a inclinação é BAIXA, então o risco é MODERADO.",
               ["Umidade MÉDIA", "Dano MÉDIO", "Inclinação BAIXA"], "moderado", "Moderado"),
        "M2": ("Se a umidade é ALTA e o dano é BAIXO e a inclinação é BAIXA, então o risco é MODERADO.",
               ["Umidade ALTA", "Dano BAIXO", "Inclinação BAIXA"], "moderado", "Moderado"),
        "M3": ("Se a umidade é MÉDIA e o dano é ALTO e a inclinação é BAIXA, então o risco é MODERADO.",
               ["Umidade MÉDIA", "Dano ALTO", "Inclinação BAIXA"], "moderado", "Moderado"),
        "M4": ("Se a umidade é BAIXA e o dano é ALTO e a inclinação é BAIXA, então o risco é MODERADO.",
               ["Umidade BAIXA", "Dano ALTO", "Inclinação BAIXA"], "moderado", "Moderado"),
        "B1": ("Se a umidade é BAIXA e o dano é BAIXO e a inclinação é BAIXA, então o risco é BAIXO.",
               ["Umidade BAIXA", "Dano BAIXO", "Inclinação BAIXA"], "baixo", "Baixo"),
        "B2": ("Se a umidade é MÉDIA e o dano é BAIXO e a inclinação é BAIXA, então o risco é BAIXO.",
               ["Umidade MÉDIA", "Dano BAIXO", "Inclinação BAIXA"], "baixo", "Baixo"),
        "B3": ("Se a umidade é BAIXA e o dano é MÉDIO e a inclinação é BAIXA, então o risco é BAIXO.",
               ["Umidade BAIXA", "Dano MÉDIO", "Inclinação BAIXA"], "baixo", "Baixo"),
    }

    regras = []
    for indice, rotulo in enumerate(RULE_LABELS):
        desc, premissas, conseq, classe = descricoes.get(rotulo, ("", [], "", ""))
        regras.append(RegraCompleta(
            id=f"R{indice + 1}",
            rotulo=rotulo,
            descricao=desc,
            premissas=premissas,
            consequente=conseq,
            classe_risco=classe,
        ))
    return regras


# ──────────────────────────────────────────────────────────────
# Aplicação
# ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Fuzzy Geotech — Inferência de Risco Geotécnico",
    description="Interface explicável do sistema fuzzy Mamdani (T08) do TCC.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def frontend() -> HTMLResponse:
    html_path = BASE_DIR / "frontend.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="frontend.html não encontrado")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/regras", response_model=RegrasResponse)
async def listar_regras() -> RegrasResponse:
    """Retorna a lista completa das 14 regras e da regra de fallback com descrições em linguagem natural."""
    return RegrasResponse(regras=_todas_regras())


@app.get("/regras/html", response_class=HTMLResponse)
async def regras_page() -> HTMLResponse:
    """Serve a página HTML com todas as regras explicadas."""
    html_path = BASE_DIR / "regras.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="regras.html não encontrado")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/infer", response_model=InferResponse)
async def infer(req: InferRequest) -> InferResponse:
    """Executa a inferência e devolve o rastro completo das quatro etapas."""
    try:
        risco = float(fg.simulate(req.umidade, float(req.inclinacao), req.dano))
        detalhes = fg._simulate_single_with_details(
            req.umidade, float(req.inclinacao), req.dano
        )
        regras, agregacao, sim, alguma_regra = _trace_regras(
            req.umidade, float(req.inclinacao), req.dano
        )

        if abs(float(detalhes["risco_crisp"]) - risco) > 1e-6:
            logger.warning("Divergência entre simulate() e detalhes: %s", risco)

        # Fallback conservador: se nenhuma regra específica disparou (ex: U=0 ou U=1),
        # assume risco ALTO como postura conservadora de segurança.
        if not alguma_regra:
            logger.warning(
                "Nenhuma regra específica disparou (U=%.2f, I=%d, D=%.2f) — fallback conservador: risco ALTO",
                req.umidade, req.inclinacao, req.dano
            )
            risco = 0.75  # Risco ALTO (conservador)
            detalhes["risco_crisp"] = 0.75
            detalhes["input_mf_degrees"] = detalhes.get("input_mf_degrees", {})
            # Agregação: risco ALTO = 1.0, demais = 0.0
            agregacao = {"risco_baixo": 0.0, "risco_moderado": 0.0, "risco_alto": 1.0, "risco_critico": 0.0}
            regras = []

        logger.info(
            "U=%.2f I=%d D=%.2f -> R=%.4f (%s), %d regras ativas",
            req.umidade, req.inclinacao, req.dano, risco,
            _classificar_risco(risco), len(regras),
        )

        return InferResponse(
            risco_crisp=round(risco, 4),
            classe=_classificar_risco(risco),
            fuzzificacao={
                chave: round(valor, 4)
                for chave, valor in detalhes["input_mf_degrees"].items()
            },
            regras_ativadas=regras,
            agregacao=agregacao,
            defuzzificacao={"centroide": round(risco, 4)},
            graficos=_montar_graficos(req.umidade, req.dano, sim, risco),
        )
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - proteção da borda HTTP
        logger.exception("Falha na inferência")
        raise HTTPException(status_code=500, detail=f"Erro na inferência: {exc}") from exc


if __name__ == "__main__":
    import os

    import uvicorn

    porta = int(os.environ.get("PORT", "8070"))
    uvicorn.run("api:app", host="127.0.0.1", port=porta, reload=True)
