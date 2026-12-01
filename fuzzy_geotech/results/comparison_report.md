# Relatório Comparativo de Funções de Pertinência
*Gerado em: 2026-11-30 21:07:59*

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
| T01_all_trap | Scen1 | 0.507 | 0.204 | 0.759 | 8.3 | 54.2 | 22.2 | 15.3 | 0.837 | 0.617 | 0.707 | 2.33 |
| T01_all_trap | Scen2 | 0.521 | 0.095 | 0.396 | 0.0 | 33.7 | 64.9 | 1.4 | 0.509 | 0.72 | 0.51 | 2.69 |
| T01_all_trap | Scen3 | 0.453 | 0.091 | 0.572 | 0.7 | 76.4 | 22.2 | 0.7 | 0.439 | 0.623 | 0.566 | 2.69 |
| T02_all_tri | Scen1 | 0.495 | 0.219 | 0.797 | 12.2 | 38.5 | 33.0 | 16.3 | 0.927 | 0.683 | 0.664 | 1.84 |
| T02_all_tri | Scen2 | 0.507 | 0.139 | 0.535 | 0.0 | 34.0 | 63.5 | 2.4 | 0.538 | 0.907 | 0.209 | 2.12 |
| T02_all_tri | Scen3 | 0.466 | 0.138 | 0.655 | 7.3 | 32.6 | 59.4 | 0.7 | 0.649 | 0.855 | 0.3 | 2.12 |
| T03_hybrid_current | Scen1 | 0.511 | 0.23 | 0.759 | 12.8 | 40.3 | 27.1 | 19.8 | 0.941 | 0.668 | 0.677 | 2.08 |
| T03_hybrid_current | Scen2 | 0.548 | 0.165 | 0.557 | 0.0 | 34.0 | 58.3 | 7.6 | 0.633 | 0.848 | 0.377 | 2.4 |
| T03_hybrid_current | Scen3 | 0.473 | 0.15 | 0.661 | 9.0 | 31.6 | 58.0 | 1.4 | 0.69 | 0.76 | 0.475 | 2.4 |
| T04_trap_u_risco | Scen1 | 0.501 | 0.197 | 0.753 | 9.0 | 47.6 | 29.2 | 14.2 | 0.871 | 0.647 | 0.654 | 1.84 |
| T04_trap_u_risco | Scen2 | 0.49 | 0.08 | 0.379 | 0.0 | 39.6 | 60.4 | 0.0 | 0.484 | 0.808 | 0.261 | 2.12 |
| T04_trap_u_risco | Scen3 | 0.46 | 0.085 | 0.541 | 0.0 | 57.3 | 42.4 | 0.3 | 0.507 | 0.714 | 0.359 | 2.12 |
| T05_both_u_d | Scen1 | 0.503 | 0.225 | 0.8 | 12.8 | 41.3 | 29.2 | 16.7 | 0.928 | 0.662 | 0.685 | 2.33 |
| T05_both_u_d | Scen2 | 0.531 | 0.151 | 0.52 | 0.0 | 33.7 | 61.8 | 4.5 | 0.58 | 0.852 | 0.367 | 2.69 |
| T05_both_u_d | Scen3 | 0.466 | 0.141 | 0.651 | 11.5 | 35.1 | 52.4 | 1.0 | 0.723 | 0.746 | 0.447 | 2.69 |
| T06_tri_u_trap_risco | Scen1 | 0.517 | 0.205 | 0.759 | 8.0 | 51.4 | 24.0 | 16.7 | 0.855 | 0.628 | 0.699 | 2.33 |
| T06_tri_u_trap_risco | Scen2 | 0.546 | 0.107 | 0.402 | 0.0 | 30.9 | 66.7 | 2.4 | 0.522 | 0.748 | 0.49 | 2.69 |
| T06_tri_u_trap_risco | Scen3 | 0.472 | 0.092 | 0.58 | 0.0 | 62.8 | 36.5 | 0.7 | 0.501 | 0.648 | 0.583 | 2.69 |
| T07_trap_u_tri_resto | Scen1 | 0.49 | 0.218 | 0.797 | 12.8 | 37.8 | 34.4 | 14.9 | 0.925 | 0.678 | 0.664 | 1.84 |
| T07_trap_u_tri_resto | Scen2 | 0.49 | 0.136 | 0.519 | 0.0 | 34.0 | 64.9 | 1.0 | 0.501 | 0.91 | 0.181 | 2.12 |
| T07_trap_u_tri_resto | Scen3 | 0.46 | 0.138 | 0.638 | 9.0 | 32.3 | 58.0 | 0.7 | 0.673 | 0.853 | 0.28 | 2.12 |
| T08_tri_u_trap_d_risco | Scen1 | 0.511 | 0.226 | 0.8 | 11.8 | 41.7 | 28.1 | 18.4 | 0.927 | 0.657 | 0.697 | 2.33 |
| T08_tri_u_trap_d_risco | Scen2 | 0.556 | 0.157 | 0.526 | 0.0 | 33.3 | 59.0 | 7.6 | 0.63 | 0.868 | 0.354 | 2.69 |
| T08_tri_u_trap_d_risco | Scen3 | 0.481 | 0.144 | 0.663 | 8.3 | 33.3 | 56.9 | 1.4 | 0.688 | 0.761 | 0.468 | 2.69 |

---

## 3. Ranking por Correlação Dano→Risco (Spearman ρ)

Maior ρ = melhor alinhamento entre p_damage e risco (esperado: positivo).

| Rank | Config | Cenário | ρ(dano→risco) | p-valor |
|------|--------|---------|---------------|----------|
| 1 | T07_trap_u_tri_resto | Scen2 | +0.9101 | 0.000000 |
| 2 | T02_all_tri | Scen2 | +0.9066 | 0.000000 |
| 3 | T08_tri_u_trap_d_risco | Scen2 | +0.8676 | 0.000000 |
| 4 | T02_all_tri | Scen3 | +0.8551 | 0.000000 |
| 5 | T07_trap_u_tri_resto | Scen3 | +0.8533 | 0.000000 |
| 6 | T05_both_u_d | Scen2 | +0.8522 | 0.000000 |
| 7 | T03_hybrid_current | Scen2 | +0.8479 | 0.000000 |
| 8 | T04_trap_u_risco | Scen2 | +0.8077 | 0.000000 |
| 9 | T08_tri_u_trap_d_risco | Scen3 | +0.7609 | 0.000000 |
| 10 | T03_hybrid_current | Scen3 | +0.7605 | 0.000000 |
| 11 | T06_tri_u_trap_risco | Scen2 | +0.7481 | 0.000000 |
| 12 | T05_both_u_d | Scen3 | +0.7464 | 0.000000 |
| 13 | T01_all_trap | Scen2 | +0.7200 | 0.000000 |
| 14 | T04_trap_u_risco | Scen3 | +0.7141 | 0.000000 |
| 15 | T02_all_tri | Scen1 | +0.6828 | 0.000000 |
| 16 | T07_trap_u_tri_resto | Scen1 | +0.6783 | 0.000000 |
| 17 | T03_hybrid_current | Scen1 | +0.6684 | 0.000000 |
| 18 | T05_both_u_d | Scen1 | +0.6621 | 0.000000 |
| 19 | T08_tri_u_trap_d_risco | Scen1 | +0.6572 | 0.000000 |
| 20 | T06_tri_u_trap_risco | Scen3 | +0.6478 | 0.000000 |
| 21 | T04_trap_u_risco | Scen1 | +0.6471 | 0.000000 |
| 22 | T06_tri_u_trap_risco | Scen1 | +0.6285 | 0.000000 |
| 23 | T01_all_trap | Scen3 | +0.6227 | 0.000000 |
| 24 | T01_all_trap | Scen1 | +0.6173 | 0.000000 |

---

## 4. Ranking por Entropia Normalizada

Maior entropia = uso mais equilibrado das 4 classes de risco.

| Rank | Config | Cenário | Entropia Norm. | Baixo% | Moderado% | Alto% | Critico% |
|------|--------|---------|----------------|--------|-----------|-------|----------|
| 1 | T03_hybrid_current | Scen1 | 0.9408 | 12.8% | 40.3% | 27.1% | 19.8% |
| 2 | T05_both_u_d | Scen1 | 0.9283 | 12.8% | 41.3% | 29.2% | 16.7% |
| 3 | T08_tri_u_trap_d_risco | Scen1 | 0.9271 | 11.8% | 41.7% | 28.1% | 18.4% |
| 4 | T02_all_tri | Scen1 | 0.9271 | 12.2% | 38.5% | 33.0% | 16.3% |
| 5 | T07_trap_u_tri_resto | Scen1 | 0.9250 | 12.8% | 37.8% | 34.4% | 14.9% |
| 6 | T04_trap_u_risco | Scen1 | 0.8710 | 9.0% | 47.6% | 29.2% | 14.2% |
| 7 | T06_tri_u_trap_risco | Scen1 | 0.8547 | 8.0% | 51.4% | 24.0% | 16.7% |
| 8 | T01_all_trap | Scen1 | 0.8371 | 8.3% | 54.2% | 22.2% | 15.3% |
| 9 | T05_both_u_d | Scen3 | 0.7226 | 11.5% | 35.1% | 52.4% | 1.0% |
| 10 | T03_hybrid_current | Scen3 | 0.6900 | 9.0% | 31.6% | 58.0% | 1.4% |
| 11 | T08_tri_u_trap_d_risco | Scen3 | 0.6877 | 8.3% | 33.3% | 56.9% | 1.4% |
| 12 | T07_trap_u_tri_resto | Scen3 | 0.6728 | 9.0% | 32.3% | 58.0% | 0.7% |
| 13 | T02_all_tri | Scen3 | 0.6495 | 7.3% | 32.6% | 59.4% | 0.7% |
| 14 | T03_hybrid_current | Scen2 | 0.6331 | 0.0% | 34.0% | 58.3% | 7.6% |
| 15 | T08_tri_u_trap_d_risco | Scen2 | 0.6303 | 0.0% | 33.3% | 59.0% | 7.6% |
| 16 | T05_both_u_d | Scen2 | 0.5798 | 0.0% | 33.7% | 61.8% | 4.5% |
| 17 | T02_all_tri | Scen2 | 0.5376 | 0.0% | 34.0% | 63.5% | 2.4% |
| 18 | T06_tri_u_trap_risco | Scen2 | 0.5219 | 0.0% | 30.9% | 66.7% | 2.4% |
| 19 | T01_all_trap | Scen2 | 0.5095 | 0.0% | 33.7% | 64.9% | 1.4% |
| 20 | T04_trap_u_risco | Scen3 | 0.5068 | 0.0% | 57.3% | 42.4% | 0.3% |
| 21 | T07_trap_u_tri_resto | Scen2 | 0.5012 | 0.0% | 34.0% | 64.9% | 1.0% |
| 22 | T06_tri_u_trap_risco | Scen3 | 0.5008 | 0.0% | 62.8% | 36.5% | 0.7% |
| 23 | T04_trap_u_risco | Scen2 | 0.4842 | 0.0% | 39.6% | 60.4% | 0.0% |
| 24 | T01_all_trap | Scen3 | 0.4393 | 0.7% | 76.4% | 22.2% | 0.7% |

---

## 5. Ranking por Amplitude do Risco

Maior amplitude = o sistema usa melhor a escala [0, 1].

| Rank | Config | Cenário | Amplitude | Mín | Máx |
|------|--------|---------|-----------|-----|-----|
| 1 | T08_tri_u_trap_d_risco | Scen1 | 0.8000 | 0.1000 | 0.9000 |
| 2 | T05_both_u_d | Scen1 | 0.8000 | 0.1000 | 0.9000 |
| 3 | T02_all_tri | Scen1 | 0.7968 | 0.1016 | 0.8984 |
| 4 | T07_trap_u_tri_resto | Scen1 | 0.7968 | 0.1016 | 0.8984 |
| 5 | T06_tri_u_trap_risco | Scen1 | 0.7591 | 0.1409 | 0.9000 |
| 6 | T01_all_trap | Scen1 | 0.7591 | 0.1409 | 0.9000 |
| 7 | T03_hybrid_current | Scen1 | 0.7591 | 0.1409 | 0.9000 |
| 8 | T04_trap_u_risco | Scen1 | 0.7534 | 0.1450 | 0.8984 |
| 9 | T08_tri_u_trap_d_risco | Scen3 | 0.6634 | 0.1934 | 0.8568 |
| 10 | T03_hybrid_current | Scen3 | 0.6605 | 0.1962 | 0.8568 |
| 11 | T02_all_tri | Scen3 | 0.6549 | 0.1998 | 0.8546 |
| 12 | T05_both_u_d | Scen3 | 0.6514 | 0.1891 | 0.8405 |
| 13 | T07_trap_u_tri_resto | Scen3 | 0.6384 | 0.1998 | 0.8382 |
| 14 | T06_tri_u_trap_risco | Scen3 | 0.5802 | 0.2519 | 0.8321 |
| 15 | T01_all_trap | Scen3 | 0.5717 | 0.2361 | 0.8077 |
| 16 | T03_hybrid_current | Scen2 | 0.5570 | 0.2929 | 0.8499 |
| 17 | T04_trap_u_risco | Scen3 | 0.5412 | 0.2639 | 0.8051 |
| 18 | T02_all_tri | Scen2 | 0.5352 | 0.2847 | 0.8200 |
| 19 | T08_tri_u_trap_d_risco | Scen2 | 0.5261 | 0.2948 | 0.8209 |
| 20 | T05_both_u_d | Scen2 | 0.5204 | 0.2744 | 0.7948 |
| 21 | T07_trap_u_tri_resto | Scen2 | 0.5194 | 0.2744 | 0.7938 |
| 22 | T06_tri_u_trap_risco | Scen2 | 0.4018 | 0.3837 | 0.7855 |
| 23 | T01_all_trap | Scen2 | 0.3960 | 0.3672 | 0.7632 |
| 24 | T04_trap_u_risco | Scen2 | 0.3791 | 0.3672 | 0.7462 |

---

## 6. Notas

- **ρ Spearman**: correlação monotônica. Positiva → p_damage alto associa-se a risco alto.
- **Entropia normalizada**: 0 = todas as amostras numa classe; 1 = distribuição perfeitamente uniforme.
- **Amplitude**: diferença entre max e min do risco crisp. Maior = mais sensível.
- **Bootstrap**: valores de p_damage reais (85) foram reamostrados com reposição para 288 (semente=42).
- **Config T08** é a configuração adotada no trabalho.

---

*Este relatório foi gerado automaticamente por `run_comparison.py`.*
