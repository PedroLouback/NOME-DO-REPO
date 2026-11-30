# Relatório Comparativo de Funções de Pertinência
*Gerado em: 2026-11-26 01:18:47*

---

## 1. Visão Geral

Total de simulações: **24** (8 configurações × 3 cenários)

**Dados de entrada:**
- Probabilidade de dano: dados reais da CNN (85 amostras, reamostradas para 288)
- Umidade e inclinação: CSVs dos três cenários de monitoramento (288 linhas cada)

---

## 2. Métricas por Configuração × Cenário

| Config | Cenário | risco_media | risco_std | risco_amplitude | classe_baixo_pct | classe_moderado_pct | classe_alto_pct | classe_critico_pct | shannon_norm_entropy | spearman_dano_risco_rho | spearman_umidade_risco_rho | regras_ativadas_media |
|--------|---------|------|------|------|------|------|------|------|------|------|------|------|
| T01_all_trap | Scen1 | 0.487 | 0.183 | 0.9 | 9.4 | 50.7 | 36.8 | 3.1 | 0.752 | 0.622 | 0.69 | 14.0 |
| T01_all_trap | Scen2 | 0.527 | 0.109 | 0.763 | 0.7 | 32.6 | 65.6 | 1.0 | 0.522 | 0.789 | 0.458 | 14.0 |
| T01_all_trap | Scen3 | 0.454 | 0.101 | 0.784 | 1.4 | 70.1 | 28.1 | 0.3 | 0.494 | 0.664 | 0.546 | 14.0 |
| T02_all_tri | Scen1 | 0.471 | 0.199 | 0.884 | 13.5 | 37.5 | 45.5 | 3.5 | 0.803 | 0.692 | 0.618 | 14.0 |
| T02_all_tri | Scen2 | 0.503 | 0.142 | 0.77 | 0.7 | 34.0 | 64.9 | 0.3 | 0.506 | 0.912 | 0.198 | 14.0 |
| T02_all_tri | Scen3 | 0.469 | 0.147 | 0.773 | 8.0 | 31.6 | 60.1 | 0.3 | 0.643 | 0.878 | 0.275 | 14.0 |
| T03_hybrid_current | Scen1 | 0.486 | 0.204 | 0.9 | 13.9 | 37.8 | 44.4 | 3.8 | 0.813 | 0.674 | 0.662 | 14.0 |
| T03_hybrid_current | Scen2 | 0.535 | 0.16 | 0.788 | 0.7 | 34.0 | 63.5 | 1.7 | 0.548 | 0.844 | 0.372 | 14.0 |
| T03_hybrid_current | Scen3 | 0.477 | 0.158 | 0.808 | 9.7 | 30.6 | 59.4 | 0.3 | 0.662 | 0.784 | 0.447 | 14.0 |
| T04_trap_u_risco | Scen1 | 0.48 | 0.175 | 0.898 | 10.1 | 46.5 | 40.3 | 3.1 | 0.766 | 0.661 | 0.64 | 14.0 |
| T04_trap_u_risco | Scen2 | 0.49 | 0.093 | 0.746 | 0.7 | 39.2 | 60.1 | 0.0 | 0.51 | 0.848 | 0.239 | 14.0 |
| T04_trap_u_risco | Scen3 | 0.459 | 0.094 | 0.748 | 0.7 | 56.2 | 43.1 | 0.0 | 0.52 | 0.751 | 0.35 | 14.0 |
| T05_both_u_d | Scen1 | 0.482 | 0.204 | 0.9 | 13.9 | 40.3 | 42.4 | 3.5 | 0.809 | 0.672 | 0.668 | 14.0 |
| T05_both_u_d | Scen2 | 0.525 | 0.153 | 0.767 | 0.7 | 33.7 | 63.9 | 1.7 | 0.546 | 0.858 | 0.356 | 14.0 |
| T05_both_u_d | Scen3 | 0.47 | 0.149 | 0.787 | 12.2 | 33.3 | 54.2 | 0.3 | 0.703 | 0.789 | 0.424 | 14.0 |
| T06_tri_u_trap_risco | Scen1 | 0.492 | 0.183 | 0.897 | 9.4 | 50.0 | 36.5 | 4.2 | 0.771 | 0.617 | 0.659 | 14.0 |
| T06_tri_u_trap_risco | Scen2 | 0.547 | 0.117 | 0.786 | 0.7 | 30.9 | 66.3 | 2.1 | 0.541 | 0.803 | 0.439 | 14.0 |
| T06_tri_u_trap_risco | Scen3 | 0.473 | 0.102 | 0.807 | 0.7 | 59.4 | 39.6 | 0.3 | 0.527 | 0.689 | 0.557 | 14.0 |
| T07_trap_u_tri_resto | Scen1 | 0.47 | 0.198 | 0.898 | 13.9 | 36.8 | 46.2 | 3.1 | 0.799 | 0.699 | 0.646 | 14.0 |
| T07_trap_u_tri_resto | Scen2 | 0.49 | 0.143 | 0.75 | 0.7 | 34.0 | 64.9 | 0.3 | 0.506 | 0.915 | 0.175 | 14.0 |
| T07_trap_u_tri_resto | Scen3 | 0.463 | 0.148 | 0.751 | 9.7 | 31.2 | 58.7 | 0.3 | 0.665 | 0.874 | 0.254 | 14.0 |
| T08_tri_u_trap_d_risco | Scen1 | 0.484 | 0.204 | 0.897 | 13.2 | 39.6 | 43.1 | 4.2 | 0.815 | 0.666 | 0.631 | 14.0 |
| T08_tri_u_trap_d_risco | Scen2 | 0.544 | 0.153 | 0.788 | 0.7 | 33.3 | 63.9 | 2.1 | 0.554 | 0.86 | 0.353 | 14.0 |
| T08_tri_u_trap_d_risco | Scen3 | 0.483 | 0.15 | 0.808 | 9.0 | 32.6 | 58.0 | 0.3 | 0.662 | 0.8 | 0.438 | 14.0 |

---

## 3. Ranking por Correlação Dano→Risco (Spearman ρ)

Maior ρ = melhor alinhamento entre p_damage e risco (esperado: positivo).

| Rank | Config | Cenário | ρ(dano→risco) | p-valor |
|------|--------|---------|---------------|----------|
| 1 | T07_trap_u_tri_resto | Scen2 | +0.9152 | 0.000000 |
| 2 | T02_all_tri | Scen2 | +0.9119 | 0.000000 |
| 3 | T02_all_tri | Scen3 | +0.8779 | 0.000000 |
| 4 | T07_trap_u_tri_resto | Scen3 | +0.8739 | 0.000000 |
| 5 | T08_tri_u_trap_d_risco | Scen2 | +0.8596 | 0.000000 |
| 6 | T05_both_u_d | Scen2 | +0.8581 | 0.000000 |
| 7 | T04_trap_u_risco | Scen2 | +0.8475 | 0.000000 |
| 8 | T03_hybrid_current | Scen2 | +0.8443 | 0.000000 |
| 9 | T06_tri_u_trap_risco | Scen2 | +0.8033 | 0.000000 |
| 10 | T08_tri_u_trap_d_risco | Scen3 | +0.8002 | 0.000000 |
| 11 | T05_both_u_d | Scen3 | +0.7895 | 0.000000 |
| 12 | T01_all_trap | Scen2 | +0.7891 | 0.000000 |
| 13 | T03_hybrid_current | Scen3 | +0.7845 | 0.000000 |
| 14 | T04_trap_u_risco | Scen3 | +0.7514 | 0.000000 |
| 15 | T07_trap_u_tri_resto | Scen1 | +0.6987 | 0.000000 |
| 16 | T02_all_tri | Scen1 | +0.6919 | 0.000000 |
| 17 | T06_tri_u_trap_risco | Scen3 | +0.6890 | 0.000000 |
| 18 | T03_hybrid_current | Scen1 | +0.6738 | 0.000000 |
| 19 | T05_both_u_d | Scen1 | +0.6722 | 0.000000 |
| 20 | T08_tri_u_trap_d_risco | Scen1 | +0.6657 | 0.000000 |
| 21 | T01_all_trap | Scen3 | +0.6640 | 0.000000 |
| 22 | T04_trap_u_risco | Scen1 | +0.6612 | 0.000000 |
| 23 | T01_all_trap | Scen1 | +0.6222 | 0.000000 |
| 24 | T06_tri_u_trap_risco | Scen1 | +0.6174 | 0.000000 |

---

## 4. Ranking por Entropia Normalizada

Maior entropia = uso mais equilibrado das 4 classes de risco.

| Rank | Config | Cenário | Entropia Norm. | Baixo% | Moderado% | Alto% | Critico% |
|------|--------|---------|----------------|--------|-----------|-------|----------|
| 1 | T08_tri_u_trap_d_risco | Scen1 | 0.8146 | 13.2% | 39.6% | 43.1% | 4.2% |
| 2 | T03_hybrid_current | Scen1 | 0.8130 | 13.9% | 37.8% | 44.4% | 3.8% |
| 3 | T05_both_u_d | Scen1 | 0.8086 | 13.9% | 40.3% | 42.4% | 3.5% |
| 4 | T02_all_tri | Scen1 | 0.8033 | 13.5% | 37.5% | 45.5% | 3.5% |
| 5 | T07_trap_u_tri_resto | Scen1 | 0.7986 | 13.9% | 36.8% | 46.2% | 3.1% |
| 6 | T06_tri_u_trap_risco | Scen1 | 0.7710 | 9.4% | 50.0% | 36.5% | 4.2% |
| 7 | T04_trap_u_risco | Scen1 | 0.7659 | 10.1% | 46.5% | 40.3% | 3.1% |
| 8 | T01_all_trap | Scen1 | 0.7520 | 9.4% | 50.7% | 36.8% | 3.1% |
| 9 | T05_both_u_d | Scen3 | 0.7027 | 12.2% | 33.3% | 54.2% | 0.3% |
| 10 | T07_trap_u_tri_resto | Scen3 | 0.6655 | 9.7% | 31.2% | 58.7% | 0.3% |
| 11 | T08_tri_u_trap_d_risco | Scen3 | 0.6624 | 9.0% | 32.6% | 58.0% | 0.3% |
| 12 | T03_hybrid_current | Scen3 | 0.6622 | 9.7% | 30.6% | 59.4% | 0.3% |
| 13 | T02_all_tri | Scen3 | 0.6432 | 8.0% | 31.6% | 60.1% | 0.3% |
| 14 | T08_tri_u_trap_d_risco | Scen2 | 0.5537 | 0.7% | 33.3% | 63.9% | 2.1% |
| 15 | T03_hybrid_current | Scen2 | 0.5481 | 0.7% | 34.0% | 63.5% | 1.7% |
| 16 | T05_both_u_d | Scen2 | 0.5465 | 0.7% | 33.7% | 63.9% | 1.7% |
| 17 | T06_tri_u_trap_risco | Scen2 | 0.5413 | 0.7% | 30.9% | 66.3% | 2.1% |
| 18 | T06_tri_u_trap_risco | Scen3 | 0.5270 | 0.7% | 59.4% | 39.6% | 0.3% |
| 19 | T01_all_trap | Scen2 | 0.5222 | 0.7% | 32.6% | 65.6% | 1.0% |
| 20 | T04_trap_u_risco | Scen3 | 0.5201 | 0.7% | 56.2% | 43.1% | 0.0% |
| 21 | T04_trap_u_risco | Scen2 | 0.5105 | 0.7% | 39.2% | 60.1% | 0.0% |
| 22 | T02_all_tri | Scen2 | 0.5060 | 0.7% | 34.0% | 64.9% | 0.3% |
| 23 | T07_trap_u_tri_resto | Scen2 | 0.5060 | 0.7% | 34.0% | 64.9% | 0.3% |
| 24 | T01_all_trap | Scen3 | 0.4938 | 1.4% | 70.1% | 28.1% | 0.3% |

---

## 5. Ranking por Amplitude do Risco

Maior amplitude = o sistema usa melhor a escala [0, 1].

| Rank | Config | Cenário | Amplitude | Mín | Máx |
|------|--------|---------|-----------|-----|-----|
| 1 | T01_all_trap | Scen1 | 0.9000 | 0.0000 | 0.9000 |
| 2 | T03_hybrid_current | Scen1 | 0.9000 | 0.0000 | 0.9000 |
| 3 | T05_both_u_d | Scen1 | 0.9000 | 0.0000 | 0.9000 |
| 4 | T04_trap_u_risco | Scen1 | 0.8977 | 0.0000 | 0.8977 |
| 5 | T07_trap_u_tri_resto | Scen1 | 0.8977 | 0.0000 | 0.8977 |
| 6 | T06_tri_u_trap_risco | Scen1 | 0.8974 | 0.0000 | 0.8974 |
| 7 | T08_tri_u_trap_d_risco | Scen1 | 0.8974 | 0.0000 | 0.8974 |
| 8 | T02_all_tri | Scen1 | 0.8836 | 0.0000 | 0.8836 |
| 9 | T03_hybrid_current | Scen3 | 0.8082 | 0.0000 | 0.8082 |
| 10 | T08_tri_u_trap_d_risco | Scen3 | 0.8082 | 0.0000 | 0.8082 |
| 11 | T06_tri_u_trap_risco | Scen3 | 0.8066 | 0.0000 | 0.8066 |
| 12 | T08_tri_u_trap_d_risco | Scen2 | 0.7879 | 0.0000 | 0.7879 |
| 13 | T03_hybrid_current | Scen2 | 0.7879 | 0.0000 | 0.7879 |
| 14 | T05_both_u_d | Scen3 | 0.7866 | 0.0000 | 0.7866 |
| 15 | T06_tri_u_trap_risco | Scen2 | 0.7855 | 0.0000 | 0.7855 |
| 16 | T01_all_trap | Scen3 | 0.7840 | 0.0000 | 0.7840 |
| 17 | T02_all_tri | Scen3 | 0.7729 | 0.0000 | 0.7729 |
| 18 | T02_all_tri | Scen2 | 0.7700 | 0.0000 | 0.7700 |
| 19 | T05_both_u_d | Scen2 | 0.7669 | 0.0000 | 0.7669 |
| 20 | T01_all_trap | Scen2 | 0.7632 | 0.0000 | 0.7632 |
| 21 | T07_trap_u_tri_resto | Scen3 | 0.7510 | 0.0000 | 0.7510 |
| 22 | T07_trap_u_tri_resto | Scen2 | 0.7503 | 0.0000 | 0.7503 |
| 23 | T04_trap_u_risco | Scen3 | 0.7482 | 0.0000 | 0.7482 |
| 24 | T04_trap_u_risco | Scen2 | 0.7462 | 0.0000 | 0.7462 |

---

## 6. Notas

- **ρ Spearman**: correlação monotônica. Positiva → p_damage alto associa-se a risco alto.
- **Entropia normalizada**: 0 = todas as amostras numa classe; 1 = distribuição perfeitamente uniforme.
- **Amplitude**: diferença entre max e min do risco crisp. Maior = mais sensível.
- **Bootstrap**: valores de p_damage reais (85) foram reamostrados com reposição para 288 (semente=42).
- **Config T08** é a configuração adotada no trabalho.

---

*Este relatório foi gerado automaticamente por `run_comparison.py`.*
