#!/usr/bin/env python3
"""Bootstrap dos intervalos de confiança de 95% das métricas da configuração T08.

Reproduz ``fuzzy_geotech/results/IC95_T08.csv`` a partir dos resultados brutos dos
três cenários. Uso, a partir da raiz do repositório::

    python3 scripts/bootstrap_ic.py

As métricas são calculadas exatamente como em ``fuzzy_geotech/run_comparison.py``:
a entropia normalizada usa a distribuição de ``risco_crisp`` em quatro faixas
fixas, e não o argmax das funções de pertinência (este produziria outra
distribuição e não reproduziria o CSV de referência).

Os valores são lidos em precisão dupla, como o motor os serializou em
``fuzzy_geotech/run_comparison.py``. Nenhuma conversão de tipo é aplicada: a
precisão simples alteraria a ordem de valores muito próximos, criando empates
artificiais e modificando o coeficiente de Spearman na sexta casa decimal. No
Cenário 1, por exemplo, o ρ passaria de 0,665710 para 0,665669, e o arquivo de
referência deixaria de ser reproduzido.

O modo ``--check`` gera a saída em memória e compara com o arquivo de
referência, sem gravá-lo::

    python3 scripts/bootstrap_ic.py --check

O gerador é reinicializado com a semente 42 a cada cenário, de modo que a
sequência de reamostragens de um cenário não dependa dos anteriores. Foi essa a
convenção usada para gerar o arquivo de referência.
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

RAIZ = Path(__file__).resolve().parents[1]
# results/ ao lado do motor; se não existir (checkout da Monografia sem results/),
# usa a do repositório TCC/fuzzy_geotech (2026-11-30).
RESULTADOS = next(
    (c for c in (RAIZ / "fuzzy_geotech" / "results", RAIZ.parent / "TCC" / "fuzzy_geotech" / "results")
     if (c / "T08_tri_u_trap_d_risco").is_dir()),
    RAIZ / "fuzzy_geotech" / "results",
)
CONFIG = "T08_tri_u_trap_d_risco"
SAIDA = RESULTADOS / "IC95_T08.csv"

N_BOOTSTRAP = 1000
SEMENTE = 42
N_AMOSTRAS = 288

# Faixas de classificação do risco, idênticas às de run_comparison.py.
FAIXAS = ((0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01))
N_CLASSES = len(FAIXAS)

COLUNAS = (
    "cenario",
    "metrica",
    "pontual",
    "media_bootstrap",
    "mediana_bootstrap",
    "ic95_inf",
    "ic95_sup",
    "n_amostras",
    "n_bootstrap",
    "semente",
)

CENARIOS = ("Scen1", "Scen2", "Scen3")
METRICAS = ("rho", "H_norm", "amplitude")


def carregar(caminho: Path) -> dict[str, np.ndarray]:
    """Lê o CSV de resultados sem estourar nas vírgulas internas do JSON."""
    with caminho.open(encoding="utf-8", newline="") as arquivo:
        linhas = list(csv.DictReader(arquivo))
    # O CSV preserva os valores serializados em precisão dupla pelo motor.
    return {
        "dano": np.array([float(linha["dano"]) for linha in linhas], dtype=np.float64),
        "risco": np.array(
            [float(linha["risco_crisp"]) for linha in linhas], dtype=np.float64
        ),
    }


def entropia_norm(risco: np.ndarray) -> float:
    """Entropia de Shannon da distribuição de risco em quatro faixas fixas.

    A entropia é normalizada por ``log2(4)``, de modo que o resultado pertence
    ao intervalo [0, 1].
    """
    total = len(risco)
    proporcoes = np.array(
        [((risco >= inf) & (risco < sup)).sum() / total for inf, sup in FAIXAS]
    )
    proporcoes = proporcoes[proporcoes > 0]
    if not proporcoes.size:
        return 0.0
    entropia = float(-(proporcoes * np.log2(proporcoes)).sum())
    return entropia / np.log2(N_CLASSES)


def metricas(dados: dict[str, np.ndarray], idx: np.ndarray | None = None) -> dict[str, float]:
    """Calcula as três métricas, opcionalmente sobre uma reamostra de índices."""
    if idx is None:
        dano = dados["dano"]
        risco = dados["risco"]
    else:
        dano = dados["dano"][idx]
        risco = dados["risco"][idx]

    return {
        "rho": float(spearmanr(dano, risco).statistic),
        "H_norm": entropia_norm(risco),
        "amplitude": float(risco.max() - risco.min()),
    }


def bootstrap(dados: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Reamostra as linhas com reposição e resume as réplicas de cada métrica."""
    n = len(dados["dano"])
    rng = np.random.default_rng(SEMENTE)
    replicas = {metrica: [] for metrica in METRICAS}

    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        valores = metricas(dados, idx)
        for metrica in METRICAS:
            replicas[metrica].append(valores[metrica])

    resumo: dict[str, dict[str, float]] = {}
    for metrica in METRICAS:
        amostras = np.array(replicas[metrica])
        resumo[metrica] = {
            "media_bootstrap": float(amostras.mean()),
            "mediana_bootstrap": float(np.median(amostras)),
            "ic95_inf": float(np.percentile(amostras, 2.5)),
            "ic95_sup": float(np.percentile(amostras, 97.5)),
        }
    return resumo


def formatar_br(valor: float) -> str:
    """Formata um número com três casas decimais e vírgula decimal."""
    return f"{valor:.3f}".replace(".", ",")


def imprimir(cenario: str, metrica: str, pontual: float, resumo: dict[str, float]) -> None:
    """Imprime uma linha legível da tabela de resultados."""
    print(
        f"{cenario:<6} {metrica:<9} "
        f"pontual={formatar_br(pontual):>5}  "
        f"media={formatar_br(resumo['media_bootstrap']):>5}  "
        f"mediana={formatar_br(resumo['mediana_bootstrap']):>5}  "
        f"IC95=[{formatar_br(resumo['ic95_inf'])}; {formatar_br(resumo['ic95_sup'])}]"
    )


def serializar(linhas: list[dict[str, object]]) -> str:
    """Serializa as linhas no mesmo formato do arquivo de referência."""
    buffer = io.StringIO()
    escritor = csv.DictWriter(buffer, fieldnames=COLUNAS, lineterminator="\n")
    escritor.writeheader()
    escritor.writerows(linhas)
    return buffer.getvalue()


def main() -> int:
    linhas_saida: list[dict[str, object]] = []

    print(
        f"Bootstrap T08: {len(CENARIOS)} cenários, "
        f"n = {N_BOOTSTRAP} reamostragens, semente = {SEMENTE}\n"
    )

    for cenario in CENARIOS:
        caminho = RESULTADOS / CONFIG / f"{cenario}_results.csv"
        dados = carregar(caminho)
        n = len(dados["dano"])
        if n != N_AMOSTRAS:
            raise ValueError(f"{caminho}: esperadas {N_AMOSTRAS} linhas, encontradas {n}")

        pontuais = metricas(dados)
        resumos = bootstrap(dados)

        for metrica in METRICAS:
            resumo = resumos[metrica]
            imprimir(cenario, metrica, pontuais[metrica], resumo)
            linhas_saida.append(
                {
                    "cenario": cenario,
                    "metrica": metrica,
                    "pontual": f"{pontuais[metrica]:.6f}",
                    "media_bootstrap": f"{resumo['media_bootstrap']:.6f}",
                    "mediana_bootstrap": f"{resumo['mediana_bootstrap']:.6f}",
                    "ic95_inf": f"{resumo['ic95_inf']:.6f}",
                    "ic95_sup": f"{resumo['ic95_sup']:.6f}",
                    "n_amostras": n,
                    "n_bootstrap": N_BOOTSTRAP,
                    "semente": SEMENTE,
                }
            )

    texto = serializar(linhas_saida)

    if "--check" in sys.argv[1:]:
        referencia = SAIDA.read_text(encoding="utf-8")
        if texto == referencia:
            print(f"\nOK: {SAIDA} reproduzido byte a byte.")
            return 0
        print(f"\nDIVERGÊNCIA em {SAIDA}")
        for numero, (gerado, esperado) in enumerate(
            zip(texto.splitlines(), referencia.splitlines()), start=1
        ):
            if gerado != esperado:
                print(
                    f"  linha {numero}:\n"
                    f"    gerado:     {gerado}\n"
                    f"    referência: {esperado}"
                )
                break
        return 1

    with SAIDA.open("w", encoding="utf-8", newline="") as arquivo:
        arquivo.write(texto)

    print(f"\nArquivo gravado: {SAIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
