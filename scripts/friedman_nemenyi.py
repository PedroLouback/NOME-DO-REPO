#!/usr/bin/env python3
"""
Teste de Friedman + pós-hoc de Nemenyi (Apêndice C da monografia).
Data: 8 configurations × 3 scenarios (blocks) = 24 observations per metric.
Metrics: ρ (Spearman dano→risco), H_norm (entropia normalizada), amplitude (risco_amplitude).
Valores reportados na monografia (Minitab):
  - ρ: χ²=19.22, p=0.008
  - H_norm: χ²=14.47, p=0.043
  - amplitude: χ²=10.90, p=0.143
This script reproduces the analysis in Python (SciPy + scikit-posthocs) for verification.
Note: Minitab and SciPy may differ slightly due to tie-handling and χ² approximation.
"""

import pandas as pd
import numpy as np
from scipy import stats
import json
import sys
from pathlib import Path

# Try to import scikit-posthocs for Nemenyi
try:
    import scikit_posthocs as sp
    HAS_SCPH = True
except ImportError:
    HAS_SCPH = False
    print("AVISO: scikit-posthocs não instalado. Nemenyi será implementado manualmente.", file=sys.stderr)


def load_comparison_data(csv_path):
    """Load comparison_summary.csv and pivot to wide format for Friedman."""
    df = pd.read_csv(csv_path)
    # Ensure consistent ordering
    configs_order = [
        'T01_all_trap', 'T02_all_tri', 'T03_hybrid_current', 'T04_trap_u_risco',
        'T05_both_u_d', 'T06_tri_u_trap_risco', 'T07_trap_u_tri_resto', 'T08_tri_u_trap_d_risco'
    ]
    scenarios_order = ['Scen1', 'Scen2', 'Scen3']
    
    df['config'] = pd.Categorical(df['config'], categories=configs_order, ordered=True)
    df['cenario'] = pd.Categorical(df['cenario'], categories=scenarios_order, ordered=True)
    df = df.sort_values(['cenario', 'config']).reset_index(drop=True)
    
    return df, configs_order, scenarios_order


def pivot_for_friedman(df, metric_col, configs_order, scenarios_order):
    """
    Pivot to matrix: rows = blocks (scenarios), cols = treatments (configs).
    Friedman expects: each row is a block, each column a treatment.
    """
    pivot = df.pivot_table(index='cenario', columns='config', values=metric_col)
    # Ensure order
    pivot = pivot.loc[scenarios_order, configs_order]
    return pivot.values  # shape (3, 8)


def friedman_test(matrix, metric_name):
    """Run Friedman test using SciPy."""
    # scipy.stats.friedmanchisquare expects *arrays, one per treatment
    # Our matrix is (blocks=3, treatments=8), so transpose to get 8 arrays of length 3
    treatments = [matrix[:, i] for i in range(matrix.shape[1])]
    stat, p = stats.friedmanchisquare(*treatments)
    return stat, p


def nemenyi_posthoc(matrix, configs_order, alpha=0.05):
    """
    Nemenyi post-hoc test.
    Critical difference (CD) = q_alpha * sqrt(k(k+1)/(6N))
    where k = n_treatments, N = n_blocks, q_alpha = studentized range statistic.
    """
    n_blocks, n_treatments = matrix.shape
    k = n_treatments
    N = n_blocks
    
    # Mean ranks per treatment (across blocks)
    # Rank within each block (row), then average across blocks
    ranks = np.argsort(np.argsort(-matrix, axis=1), axis=1) + 1  # rank 1 = highest value (descending)
    mean_ranks = ranks.mean(axis=0)
    
    # Critical value q_alpha for k treatments, infinite df (approximation)
    # Using Tukey's studentized range distribution
    # For Nemenyi, we use q_alpha(k, inf) at alpha
    # Common values for alpha=0.05: k=8 -> q ≈ 3.314
    q_alpha_table = {
        2: 2.772, 3: 3.054, 4: 3.233, 5: 3.357, 6: 3.450,
        7: 3.523, 8: 3.583, 9: 3.633, 10: 3.675
    }
    q_alpha = q_alpha_table.get(k, 3.6)  # fallback
    
    # Critical difference
    cd = q_alpha * np.sqrt(k * (k + 1) / (6 * N))
    
    # Pairwise comparisons
    pairs = []
    for i in range(k):
        for j in range(i+1, k):
            diff = abs(mean_ranks[i] - mean_ranks[j])
            significant = diff > cd
            pairs.append({
                'treatment_i': configs_order[i],
                'treatment_j': configs_order[j],
                'mean_rank_i': round(mean_ranks[i], 4),
                'mean_rank_j': round(mean_ranks[j], 4),
                'rank_diff': round(diff, 4),
                'critical_difference': round(cd, 4),
                'significant': bool(significant)
            })
    
    return {
        'mean_ranks': {configs_order[i]: round(mean_ranks[i], 4) for i in range(k)},
        'critical_difference': round(cd, 4),
        'q_alpha': q_alpha,
        'pairwise': pairs
    }


def nemenyi_scp(matrix, configs_order):
    """Nemenyi using scikit-posthocs if available."""
    if not HAS_SCPH:
        return None
    # scikit-posthocs expects data as list of arrays per treatment
    treatments = [matrix[:, i] for i in range(matrix.shape[1])]
    try:
        result = sp.posthoc_nemenyi_friedman(treatments)
        # result is a DataFrame with p-values
        pairs = []
        for i in range(len(configs_order)):
            for j in range(i+1, len(configs_order)):
                pval = result.iloc[i, j]
                pairs.append({
                    'treatment_i': configs_order[i],
                    'treatment_j': configs_order[j],
                    'p_value': round(float(pval), 6),
                    'significant': bool(pval < 0.05)
                })
        return {'pairwise_pvalues': pairs}
    except Exception as e:
        print(f"Erro no scikit-posthocs: {e}", file=sys.stderr)
        return None


def main():
    raiz = Path(__file__).resolve().parents[1]
    csv_path = raiz / 'fuzzy_geotech' / 'results' / 'comparison_summary.csv'
    
    df, configs_order, scenarios_order = load_comparison_data(csv_path)
    
    metrics = {
        'rho': 'spearman_dano_risco_rho',
        'h_norm': 'shannon_norm_entropy',
        'amplitude': 'risco_amplitude'
    }
    
    results = {
        'metadata': {
            'n_blocks': len(scenarios_order),
            'n_treatments': len(configs_order),
            'blocks': scenarios_order,
            'treatments': configs_order,
            'ranking_direction': 'descending (rank 1 = highest value)',
            'note': 'Direction matches run_comparison.py (ascending=False for all three metrics). For H_norm, this does NOT align with target range [0.45, 0.55] - see P048/Q17.'
        },
        'metrics': {}
    }
    
    for metric_name, col in metrics.items():
        print(f"\n=== {metric_name.upper()} ===")
        matrix = pivot_for_friedman(df, col, configs_order, scenarios_order)
        print(f"Matrix shape: {matrix.shape} (blocks × treatments)")
        print(f"Matrix:\n{np.round(matrix, 4)}")
        
        # Friedman test
        chi2, p = friedman_test(matrix, metric_name)
        print(f"Friedman χ² = {chi2:.4f}, p = {p:.6f}")
        
        # Nemenyi post-hoc (manual)
        nemenyi = nemenyi_posthoc(matrix, configs_order)
        print(f"Mean ranks: {nemenyi['mean_ranks']}")
        print(f"Critical difference (CD): {nemenyi['critical_difference']:.4f}")
        print(f"q_alpha (k={len(configs_order)}, inf df): {nemenyi['q_alpha']}")
        
        # Count significant pairs
        sig_pairs = [p for p in nemenyi['pairwise'] if p['significant']]
        print(f"Significant pairwise differences (p<0.05): {len(sig_pairs)} / {len(nemenyi['pairwise'])}")
        for sp in sig_pairs:
            print(f"  {sp['treatment_i']} vs {sp['treatment_j']}: rank diff = {sp['rank_diff']:.4f} > CD")
        
        # Also try scikit-posthocs
        scph = nemenyi_scp(matrix, configs_order)
        
        results['metrics'][metric_name] = {
            'friedman': {
                'chi2': round(chi2, 4),
                'p_value': round(p, 6),
                'df': len(configs_order) - 1
            },
            'mean_ranks': nemenyi['mean_ranks'],
            'nemenyi_manual': {
                'critical_difference': nemenyi['critical_difference'],
                'q_alpha': nemenyi['q_alpha'],
                'pairwise': nemenyi['pairwise']
            },
            'nemenyi_scp': scph
        }
    
    # Save results
    output_dir = raiz / 'fuzzy_geotech' / 'results' / 'friedman'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / 'friedman_nemenyi_results.json'
    output_csv = output_dir / 'friedman_nemenyi_pairwise.csv'
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResultados salvos em: {output_json}")
    
    # Save pairwise as CSV for easy reading
    rows = []
    for metric_name in metrics:
        for pair in results['metrics'][metric_name]['nemenyi_manual']['pairwise']:
            row = {'metric': metric_name, **pair}
            rows.append(row)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Pairwise CSV salvo em: {output_csv}")
    
    # Print summary table for LaTeX
    print("\n=== RESUMO PARA LATEX ===")
    print("Métrica & χ² & p-valor & Nemenyi (p>0.05?) \\\\")
    for metric_name in metrics:
        m = results['metrics'][metric_name]
        chi2 = m['friedman']['chi2']
        p = m['friedman']['p_value']
        nemenyi_sig = any(p['significant'] for p in m['nemenyi_manual']['pairwise'])
        nemenyi_str = "Sim" if nemenyi_sig else "Não (p>0.05)"
        print(f"{metric_name} & {chi2:.2f} & {p:.3f} & {nemenyi_str} \\\\")


if __name__ == '__main__':
    main()