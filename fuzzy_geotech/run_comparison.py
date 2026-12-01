#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_comparison.py
=================
Script que executa simulações fuzzy com múltiplas configurações de funções
de pertinência nos três cenários de sensoriamento, usando dados reais da CNN.

Saída: pasta results/ com CSVs de resultado, métricas JSON e relatório comparativo.
"""

import json
import pathlib
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from fuzzy_geotech import FuzzyGeotech

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─────────────────────────────────────────────────────────────
# Configurações de funções de pertinência
# ─────────────────────────────────────────────────────────────
# Cada config é um dict {variavel: {"conjunto": "forma", ...}}

MF_CONFIGS = {
    "T01_all_trap": {
        "desc": "Todas trapezoidais",
        "umidade": {"baixo": "trapezoidal", "medio": "trapezoidal", "alto": "trapezoidal"},
        "inclinacao": {"baixo": "trapezoidal", "alto": "trapezoidal"},
        "dano": {"baixo": "trapezoidal", "medio": "trapezoidal", "alto": "trapezoidal"},
        "risco": {"baixo": "trapezoidal", "moderado": "trapezoidal", "alto": "trapezoidal", "critico": "trapezoidal"},
    },
    "T02_all_tri": {
        "desc": "Todas triangulares",
        "umidade": {"baixo": "triangular", "medio": "triangular", "alto": "triangular"},
        "inclinacao": {"baixo": "triangular", "alto": "triangular"},
        "dano": {"baixo": "triangular", "medio": "triangular", "alto": "triangular"},
        "risco": {"baixo": "triangular", "moderado": "triangular", "alto": "triangular", "critico": "triangular"},
    },
    "T03_hybrid_current": {
        "desc": "Híbrida: trap (extremidades) + tri (meio)",
        "umidade": {"baixo": "trapezoidal", "medio": "triangular", "alto": "trapezoidal"},
        "inclinacao": {"baixo": "triangular", "alto": "triangular"},
        "dano": {"baixo": "trapezoidal", "medio": "triangular", "alto": "trapezoidal"},
        "risco": {"baixo": "trapezoidal", "moderado": "triangular", "alto": "triangular", "critico": "trapezoidal"},
    },
    "T04_trap_u_risco": {
        "desc": "Trap na umidade e risco; tri no resto",
        "umidade": {"baixo": "trapezoidal", "medio": "trapezoidal", "alto": "trapezoidal"},
        "inclinacao": {"baixo": "triangular", "alto": "triangular"},
        "dano": {"baixo": "triangular", "medio": "triangular", "alto": "triangular"},
        "risco": {"baixo": "trapezoidal", "moderado": "trapezoidal", "alto": "trapezoidal", "critico": "trapezoidal"},
    },
    "T05_both_u_d": {
        "desc": "Both (trap+tri) em umidade e dano; tri no resto",
        "umidade": {"baixo": "both", "medio": "both", "alto": "both"},
        "inclinacao": {"baixo": "triangular", "alto": "triangular"},
        "dano": {"baixo": "both", "medio": "both", "alto": "both"},
        "risco": {"baixo": "triangular", "moderado": "triangular", "alto": "triangular", "critico": "triangular"},
    },
    "T06_tri_u_trap_risco": {
        "desc": "Tri na umidade; trap no restante",
        "umidade": {"baixo": "triangular", "medio": "triangular", "alto": "triangular"},
        "inclinacao": {"baixo": "trapezoidal", "alto": "trapezoidal"},
        "dano": {"baixo": "trapezoidal", "medio": "trapezoidal", "alto": "trapezoidal"},
        "risco": {"baixo": "trapezoidal", "moderado": "trapezoidal", "alto": "trapezoidal", "critico": "trapezoidal"},
    },
    "T07_trap_u_tri_resto": {
        "desc": "Trap na umidade; tri em inclinação, dano e risco",
        "umidade": {"baixo": "trapezoidal", "medio": "trapezoidal", "alto": "trapezoidal"},
        "inclinacao": {"baixo": "triangular", "alto": "triangular"},
        "dano": {"baixo": "triangular", "medio": "triangular", "alto": "triangular"},
        "risco": {"baixo": "triangular", "moderado": "triangular", "alto": "triangular", "critico": "triangular"},
    },
    "T08_tri_u_trap_d_risco": {
        "desc": "Tri na umidade; trap no dano e risco",
        "umidade": {"baixo": "triangular", "medio": "triangular", "alto": "triangular"},
        "inclinacao": {"baixo": "trapezoidal", "alto": "trapezoidal"},
        "dano": {"baixo": "trapezoidal", "medio": "trapezoidal", "alto": "trapezoidal"},
        "risco": {"baixo": "triangular", "moderado": "triangular", "alto": "triangular", "critico": "triangular"},
    },
}

# ─────────────────────────────────────────────────────────────
# Cenários de sensoriamento
# ─────────────────────────────────────────────────────────────
SCENARIOS = {
    "Scen1": {"csv": "sensor_data - Scen1.csv", "desc": "Cenário 1 (transição seco→úmido→muito úmido)"},
    "Scen2": {"csv": "sensor_data - Scen2.csv", "desc": "Cenário 2 (úmido estável, ~0.7-0.8)"},
    "Scen3": {"csv": "sensor_data - Scen3.csv", "desc": "Cenário 3 (flutuação média, ~0.55-0.8)"},
}

# Diretório base do projeto
BASE_DIR = pathlib.Path(__file__).resolve().parent
CNN_CSV = BASE_DIR / "cnn_test_predictions.csv"
RESULTS_DIR = BASE_DIR / "results"


# ─────────────────────────────────────────────────────────────
# Métricas de comparação
# ─────────────────────────────────────────────────────────────
def compute_metrics(df: pd.DataFrame) -> dict:
    """Calcula métricas de qualidade para um resultado de simulação."""
    risco = df["risco_crisp"].values
    p_damage = df["dano"].values
    umidade = df["umidade"].values
    n_total = len(df)

    # Distribuição das classes de risco
    classes = {"baixo": 0.0, "moderado": 0.0, "alto": 0.0, "critico": 0.0}
    for k, lo, hi in [("baixo", 0.0, 0.25), ("moderado", 0.25, 0.50), ("alto", 0.50, 0.75), ("critico", 0.75, 1.01)]:
        classes[k] = float(((risco >= lo) & (risco < hi)).sum() / n_total)

    # Shannon entropy (normalizada)
    props = np.array([classes[k] for k in classes if classes[k] > 0])
    if len(props) > 0:
        entropy = float(-np.sum(props * np.log2(props + 1e-12)))
        max_entropy = np.log2(len(classes))
        norm_entropy = entropy / max_entropy
    else:
        entropy = 0.0
        norm_entropy = 0.0

    # Correlações de Spearman (p_value incluso)
    rho_dano_risco, p_dano_risco = stats.spearmanr(p_damage, risco)
    rho_umidade_risco, p_umidade_risco = stats.spearmanr(umidade, risco)

    # Contagem média de regras ativadas
    n_rules_activated = 0
    if "activated_rules" in df.columns:
        for val in df["activated_rules"]:
            if isinstance(val, str) and val:
                n_rules_activated += len(val.split(";"))
            elif isinstance(val, list):
                n_rules_activated += len(val)
        n_rules_activated = n_rules_activated / n_total

    # Classes pelos cortes da classificação do TCC (cruzamentos 0,225 / 0,525 / 0,775).
    # As faixas uniformes acima (0,25 / 0,50 / 0,75) ficam para a entropia, como
    # nas versões anteriores (reprodução do Apêndice C).
    cortes = {"baixo": 0.0, "moderado": 0.0, "alto": 0.0, "critico": 0.0}
    for k, lo, hi in [("baixo", 0.0, 0.225), ("moderado", 0.225, 0.525), ("alto", 0.525, 0.775), ("critico", 0.775, 1.01)]:
        cortes[k] = float(((risco >= lo) & (risco < hi)).sum() / n_total)
    props_c = np.array([v for v in cortes.values() if v > 0])
    norm_entropy_cortes = float(-np.sum(props_c * np.log2(props_c)) / np.log2(4)) if len(props_c) else 0.0

    n_regras = np.array([len(v.split(";")) if isinstance(v, str) and v else 0 for v in df["activated_rules"]]) \
        if "activated_rules" in df.columns else np.zeros(n_total)
    n_fallback = int(df["fallback_usado"].sum()) if "fallback_usado" in df.columns else 0

    return {
        "n_amostras": n_total,
        "risco_media": float(np.mean(risco)),
        "risco_std": float(np.std(risco)),
        "risco_min": float(np.min(risco)),
        "risco_max": float(np.max(risco)),
        "risco_amplitude": float(np.max(risco) - np.min(risco)),
        "risco_q25": float(np.percentile(risco, 25)),
        "risco_q75": float(np.percentile(risco, 75)),
        "classe_baixo_pct": round(classes["baixo"] * 100, 1),
        "classe_moderado_pct": round(classes["moderado"] * 100, 1),
        "classe_alto_pct": round(classes["alto"] * 100, 1),
        "classe_critico_pct": round(classes["critico"] * 100, 1),
        "shannon_entropy": round(entropy, 4),
        "shannon_norm_entropy": round(norm_entropy, 4),
        "spearman_dano_risco_rho": round(float(rho_dano_risco), 4),
        "spearman_dano_risco_p": round(float(p_dano_risco), 6),
        "spearman_umidade_risco_rho": round(float(rho_umidade_risco), 4),
        "spearman_umidade_risco_p": round(float(p_umidade_risco), 6),
        "regras_ativadas_media": round(float(n_rules_activated), 2),
        "regras_ativadas_max": int(n_regras.max()),
        "amostras_sem_regra": int((n_regras == 0).sum()),
        "fallback_chamado": n_fallback,
        "classe_baixo_pct_cortes": round(cortes["baixo"] * 100, 1),
        "classe_moderado_pct_cortes": round(cortes["moderado"] * 100, 1),
        "classe_alto_pct_cortes": round(cortes["alto"] * 100, 1),
        "classe_critico_pct_cortes": round(cortes["critico"] * 100, 1),
        "shannon_norm_entropy_cortes": round(norm_entropy_cortes, 4),
    }


# ─────────────────────────────────────────────────────────────
# Função principal
# ─────────────────────────────────────────────────────────────
def run_all():
    """Executa todas as combinações config × cenário e gera saídas."""
    RESULTS_DIR.mkdir(exist_ok=True)

    all_metrics = []  # Para compilar no comparison_summary

    total = len(MF_CONFIGS) * len(SCENARIOS)
    done = 0

    print(f"{'='*60}")
    print(f"  COMPARAÇÃO DE FUNÇÕES DE PERTINÊNCIA FUZZY")
    print(f"  {len(MF_CONFIGS)} configurações × {len(SCENARIOS)} cenários = {total} simulações")
    print(f"  Dados reais da CNN: {CNN_CSV}")
    print(f"  Resultados em: {RESULTS_DIR}")
    print(f"{'='*60}\n")

    for config_name, config_info in MF_CONFIGS.items():
        config_desc = config_info["desc"]

        # Monta o shape_dict para load_membership_functions
        shape_dict = {
            "umidade": config_info["umidade"],
            "inclinacao": config_info["inclinacao"],
            "dano": config_info["dano"],
            "risco": config_info["risco"],
        }

        # Pasta de saída deste config
        config_dir = RESULTS_DIR / config_name
        config_dir.mkdir(exist_ok=True)

        print(f"[{config_name}] {config_desc}")

        for scen_name, scen_info in SCENARIOS.items():
            done += 1
            sensor_csv = BASE_DIR / scen_info["csv"]
            print(f"  ({done}/{total}) {scen_name}...", end=" ", flush=True)

            try:
                # 1. Instancia e configura
                fg = FuzzyGeotech()
                fg.load_membership_functions(shape_dict)
                fg.build_system()

                # 2. Simula (auto_align=True faz bootstrap dos 85 p_damage para 288)
                df_result = fg.simulate_from_csv(
                    sensor_csv=str(sensor_csv),
                    cnn_csv=str(CNN_CSV),
                    is_sigmoid_intact=False,
                    auto_align=True,
                    align_seed=42,
                    progress_bar=False,
                )

                # 3. Calcula métricas
                metrics = compute_metrics(df_result)
                metrics["config"] = config_name
                metrics["config_desc"] = config_desc
                metrics["cenario"] = scen_name
                metrics["cenario_desc"] = scen_info["desc"]

                # 4. Salva CSV do resultado
                csv_path = config_dir / f"{scen_name}_results.csv"
                df_result.to_csv(csv_path, index=False)

                # 5. Salva JSON das métricas
                json_path = config_dir / f"{scen_name}_metrics.json"
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(metrics, f, ensure_ascii=False, indent=2)

                all_metrics.append(metrics)
                print(f"OK (risco medio={metrics['risco_media']:.3f}, corr(dano,r)={metrics['spearman_dano_risco_rho']:+.3f})")

            except Exception as e:
                print(f"ERRO: {e}")
                all_metrics.append({
                    "config": config_name,
                    "config_desc": config_desc,
                    "cenario": scen_name,
                    "cenario_desc": scen_info["desc"],
                    "erro": str(e),
                })

    # ─────────────────────────────────────────────────────────────
    # Salva comparison_summary.csv
    # ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  GERANDO RELATÓRIOS...")
    print(f"{'='*60}")

    df_summary = pd.DataFrame(all_metrics)
    summary_path = RESULTS_DIR / "comparison_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"  Salvo: {summary_path}")

    # ─────────────────────────────────────────────────────────────
    # Salva configs_metadata.csv
    # ─────────────────────────────────────────────────────────────
    configs_df = pd.DataFrame([
        {"config": k, "desc": v["desc"],
         "umidade": "|".join(f"{t}:{s}" for t, s in v["umidade"].items()),
         "inclinacao": "|".join(f"{t}:{s}" for t, s in v["inclinacao"].items()),
         "dano": "|".join(f"{t}:{s}" for t, s in v["dano"].items()),
         "risco": "|".join(f"{t}:{s}" for t, s in v["risco"].items())}
        for k, v in MF_CONFIGS.items()
    ])
    configs_df.to_csv(RESULTS_DIR / "configs_metadata.csv", index=False)
    print(f"  Salvo: {RESULTS_DIR / 'configs_metadata.csv'}")

    # ─────────────────────────────────────────────────────────────
    # Gera relatório Markdown comparativo
    # ─────────────────────────────────────────────────────────────
    report = generate_report(df_summary)
    report_path = RESULTS_DIR / "comparison_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"  Salvo: {report_path}")

    print(f"\n{'='*60}")
    print(f"  CONCLUÍDO! {len(all_metrics)} simulações processadas.")
    print(f"  Resultados em: {RESULTS_DIR}")
    print(f"{'='*60}")

    return df_summary


def generate_report(df: pd.DataFrame) -> str:
    """Gera relatório Markdown comparativo de todas as configurações."""
    lines = [
        "# Relatório Comparativo de Funções de Pertinência\n",
        f"*Gerado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n",
        "---\n\n",
        "## 1. Visão Geral\n\n",
        f"Total de simulações: **{len(df)}** "
        f"({df['config'].nunique()} configurações × {df['cenario'].nunique()} cenários)\n\n",
        "**Dados de entrada:**\n",
        "- Probabilidade de dano: dados reais da CNN (85 amostras, reamostradas para 288)\n",
        "- Umidade e inclinação: CSVs dos três cenários de monitoramento (288 linhas cada)\n\n",
        "---\n\n",
        "## 2. Métricas por Configuração × Cenário\n\n",
    ]

    # Tabela principal
    metrics_cols = [
        "risco_media", "risco_std", "risco_amplitude",
        "classe_baixo_pct", "classe_moderado_pct", "classe_alto_pct", "classe_critico_pct",
        "shannon_norm_entropy", "spearman_dano_risco_rho", "spearman_umidade_risco_rho",
        "regras_ativadas_media",
    ]

    header = "| Config | Cenário | " + " | ".join(metrics_cols) + " |\n"
    sep = "|--------|---------|" + "|".join(["------"] * len(metrics_cols)) + "|\n"
    lines.append(header)
    lines.append(sep)

    for _, row in df.iterrows():
        vals = [str(round(row.get(c, 0), 3)) for c in metrics_cols]
        lines.append(f"| {row['config']} | {row['cenario']} | " + " | ".join(vals) + " |\n")

    lines.append("\n---\n\n")

    # Ranking por Spearman (dano → risco)
    lines.append("## 3. Ranking por Correlação Dano→Risco (Spearman ρ)\n\n")
    lines.append("Maior ρ = melhor alinhamento entre p_damage e risco (esperado: positivo).\n\n")

    ranking = df.dropna(subset=["spearman_dano_risco_rho"]).sort_values("spearman_dano_risco_rho", ascending=False)
    lines.append("| Rank | Config | Cenário | ρ(dano→risco) | p-valor |\n")
    lines.append("|------|--------|---------|---------------|----------|\n")
    for rank, (_, row) in enumerate(ranking.iterrows(), 1):
        lines.append(
            f"| {rank} | {row['config']} | {row['cenario']} | "
            f"{row['spearman_dano_risco_rho']:+.4f} | {row['spearman_dano_risco_p']:.6f} |\n"
        )

    lines.append("\n---\n\n")

    # Ranking por entropia
    lines.append("## 4. Ranking por Entropia Normalizada\n\n")
    lines.append("Maior entropia = uso mais equilibrado das 4 classes de risco.\n\n")

    ranking_ent = df.dropna(subset=["shannon_norm_entropy"]).sort_values("shannon_norm_entropy", ascending=False)
    lines.append("| Rank | Config | Cenário | Entropia Norm. | Baixo% | Moderado% | Alto% | Critico% |\n")
    lines.append("|------|--------|---------|----------------|--------|-----------|-------|----------|\n")
    for rank, (_, row) in enumerate(ranking_ent.iterrows(), 1):
        lines.append(
            f"| {rank} | {row['config']} | {row['cenario']} | "
            f"{row['shannon_norm_entropy']:.4f} | "
            f"{row.get('classe_baixo_pct', 0)}% | "
            f"{row.get('classe_moderado_pct', 0)}% | "
            f"{row.get('classe_alto_pct', 0)}% | "
            f"{row.get('classe_critico_pct', 0)}% |\n"
        )

    lines.append("\n---\n\n")

    # Ranking por amplitude
    lines.append("## 5. Ranking por Amplitude do Risco\n\n")
    lines.append("Maior amplitude = o sistema usa melhor a escala [0, 1].\n\n")

    ranking_amp = df.dropna(subset=["risco_amplitude"]).sort_values("risco_amplitude", ascending=False)
    lines.append("| Rank | Config | Cenário | Amplitude | Mín | Máx |\n")
    lines.append("|------|--------|---------|-----------|-----|-----|\n")
    for rank, (_, row) in enumerate(ranking_amp.iterrows(), 1):
        lines.append(
            f"| {rank} | {row['config']} | {row['cenario']} | "
            f"{row['risco_amplitude']:.4f} | {row['risco_min']:.4f} | {row['risco_max']:.4f} |\n"
        )

    lines.append("\n---\n\n")

    # Notas
    lines.append("## 6. Notas\n\n")
    lines.append("- **ρ Spearman**: correlação monotônica. Positiva → p_damage alto associa-se a risco alto.\n")
    lines.append("- **Entropia normalizada**: 0 = todas as amostras numa classe; 1 = distribuição perfeitamente uniforme.\n")
    lines.append("- **Amplitude**: diferença entre max e min do risco crisp. Maior = mais sensível.\n")
    lines.append("- **Bootstrap**: valores de p_damage reais (85) foram reamostrados com reposição para 288 (semente=42).\n")
    lines.append("- **Config T08** é a configuração adotada no trabalho.\n\n")

    lines.append("---\n\n")
    lines.append("*Este relatório foi gerado automaticamente por `run_comparison.py`.*\n")

    return "".join(lines)


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_all()
