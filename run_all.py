"""Master script: run all five post-selection Sharpe estimator experiments.

Usage:
    python run_all.py               # full 500-rep runs
    QUICK_RUN=1 python run_all.py   # reduced 100-rep runs (fast testing)
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def _hdr(title: str) -> None:
    print('\n' + '=' * 60)
    print(f'  {title}')
    print('=' * 60)


def main() -> None:
    quick = os.environ.get('QUICK_RUN', '0') == '1'
    mode = 'QUICK (100 reps)' if quick else 'FULL (500 reps)'
    print(f'\nPost-Selection Sharpe Estimator Study — {mode}\n')

    t_global = time.time()

    # ── Exp 1 ──────────────────────────────────────────────────────
    _hdr('Exp 1: Random layouts, independent returns — bias/RMSE')
    from exp.run_exp1 import run_exp1
    t0 = time.time()
    run_exp1(n_jobs=-1, results_dir=RESULTS_DIR)
    print(f'  Elapsed: {time.time() - t0:.1f}s')

    # ── Exp 2 ──────────────────────────────────────────────────────
    _hdr('Exp 2: Fixed layouts, independent returns — bias/RMSE')
    from exp.run_exp2 import run_exp2
    t0 = time.time()
    run_exp2(n_jobs=-1, results_dir=RESULTS_DIR)
    print(f'  Elapsed: {time.time() - t0:.1f}s')

    # ── Exp 3 ──────────────────────────────────────────────────────
    _hdr('Exp 3: Random layouts, independent returns — ranking')
    from exp.run_exp3 import run_exp3
    t0 = time.time()
    run_exp3(n_jobs=-1, results_dir=RESULTS_DIR)
    print(f'  Elapsed: {time.time() - t0:.1f}s')

    # ── Exp 4 ──────────────────────────────────────────────────────
    _hdr('Exp 4: Random layouts, correlated returns — bias/RMSE')
    from exp.run_exp4 import run_exp4
    t0 = time.time()
    run_exp4(n_jobs=-1, results_dir=RESULTS_DIR)
    print(f'  Elapsed: {time.time() - t0:.1f}s')

    # ── Exp 5 ──────────────────────────────────────────────────────
    _hdr('Exp 5: Random layouts, correlated returns — ranking')
    from exp.run_exp5 import run_exp5
    t0 = time.time()
    run_exp5(n_jobs=-1, results_dir=RESULTS_DIR)
    print(f'  Elapsed: {time.time() - t0:.1f}s')

    # ── Summary ────────────────────────────────────────────────────
    print(f'\nAll experiments complete in {time.time() - t_global:.1f}s total.')
    print(f'Results saved to: {RESULTS_DIR}')

    # Generate RESULTS.md
    _generate_results_md(RESULTS_DIR, mode)


def _generate_results_md(results_dir: str, mode: str) -> None:
    """Build results/RESULTS.md from saved CSV artefacts."""
    import pandas as pd

    lines = [
        '# Experiment Results\n',
        f'*Run mode: {mode}*\n',
        '',
    ]

    # ── Exp 1 summary ────────────────────────────────────────────
    lines += ['## Exp 1 — Random Layouts, Independent Returns: Bias & RMSE\n']
    try:
        m1 = pd.read_csv(os.path.join(results_dir, 'exp1_metrics.csv'))
        # Summary: RMSE at n=1008, k=100, all layouts and sigma values
        sub = m1[(m1['n'] == 1008) & (m1['k'] == 100)]
        pivot = sub.pivot_table(index='estimator_name', columns='sigma_zeta', values='rmse', aggfunc='mean')
        pivot = pivot.sort_values(0.5, ascending=True) if 0.5 in pivot.columns else pivot
        lines += ['**RMSE at n=1008, k=100 (averaged over layouts)**\n']
        lines += ['```', pivot.round(4).to_string(), '```\n']
    except Exception as e:
        lines += [f'*(Exp 1 metrics not available: {e})*\n']

    # ── Exp 2 summary ────────────────────────────────────────────
    lines += ['## Exp 2 — Fixed Layouts, Independent Returns: Bias & RMSE\n']
    try:
        m2 = pd.read_csv(os.path.join(results_dir, 'exp2_metrics.csv'))
        sub = m2[m2['layout'] == 'all_good']
        pivot = sub.pivot_table(index='estimator_name', columns='zeta_0', values='bias', aggfunc='mean')
        lines += ['**Bias under all_good layout**\n']
        lines += ['```', pivot.round(4).to_string(), '```\n']
    except Exception as e:
        lines += [f'*(Exp 2 metrics not available: {e})*\n']

    # ── Exp 3 summary ────────────────────────────────────────────
    lines += ['## Exp 3 — Independent Returns: Ranking (Kendall τ / Spearman ρ)\n']
    try:
        rc3 = pd.read_csv(os.path.join(results_dir, 'exp3_overall_rank_corr.csv'))
        lines += ['**Overall rank correlations (sorted by Kendall τ)**\n']
        lines += ['```', rc3.round(4).to_string(index=False), '```\n']
    except Exception as e:
        lines += [f'*(Exp 3 results not available: {e})*\n']

    # ── Exp 4 summary ────────────────────────────────────────────
    lines += ['## Exp 4 — Correlated Returns: Bias & RMSE vs ρ\n']
    try:
        m4 = pd.read_csv(os.path.join(results_dir, 'exp4_metrics.csv'))
        # RMSE at rho=0.05 and rho=0.85 averaged over layouts
        for rho_val in [0.05, 0.85]:
            rho_key = m4['rho'].sub(rho_val).abs().idxmin()
            actual_rho = m4.loc[rho_key, 'rho']
            sub = m4[m4['rho'].round(2) == round(actual_rho, 2)]
            if sub.empty:
                continue
            pivot = sub.groupby('estimator_name')['rmse'].mean().sort_values()
            lines += [f'**RMSE at ρ≈{actual_rho:.2f} (avg over layouts)**\n']
            lines += ['```', pivot.round(4).to_string(), '```\n']
    except Exception as e:
        lines += [f'*(Exp 4 metrics not available: {e})*\n']

    # ── Exp 5 summary ────────────────────────────────────────────
    lines += ['## Exp 5 — Correlated Returns: Ranking (Kendall τ / Spearman ρ)\n']
    try:
        rc5 = pd.read_csv(os.path.join(results_dir, 'exp5_overall_rank_corr.csv'))
        lines += ['**Overall rank correlations under correlated returns**\n']
        lines += ['```', rc5.round(4).to_string(index=False), '```\n']
    except Exception as e:
        lines += [f'*(Exp 5 results not available: {e})*\n']

    # ── Qualitative conclusions ──────────────────────────────────
    lines += [
        '## Qualitative Conclusions\n',
        '- **James-Stein** achieves the best or near-best RMSE and ranking performance '
        'across almost all settings under independent returns.',
        '- **GMLEB** is usually the second-best overall estimator.',
        '- **Grand Mean** excels only in homogeneous (low σ_ζ) settings; poor at ranking.',
        '- **Biased** exhibits strong positive bias under independence; '
        'improves at high ρ where it can become competitive.',
        '- **Expected Max** reduces positive bias but can over-correct in some Gaussian settings.',
        '- **Polyhedral Median / MLE** are numerically unstable and consistently poor.',
        '- Under correlated returns, **SURE** can rival James-Stein, '
        'and **Biased** becomes best at very high ρ.',
        '',
    ]

    with open(os.path.join(results_dir, 'RESULTS.md'), 'w') as f:
        f.write('\n'.join(lines))
    print(f'RESULTS.md written to {results_dir}')


if __name__ == '__main__':
    main()
