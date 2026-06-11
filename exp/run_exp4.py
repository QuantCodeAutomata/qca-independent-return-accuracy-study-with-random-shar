"""Exp 4: Correlated-return accuracy study with random Sharpe-ratio layouts."""
import sys
sys.path.insert(0, '/workspace/project')

import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from typing import List, Dict

from src.simulation import generate_zeta, simulate_correlated_returns, compute_sample_sharpe, sort_and_align, ANN_TO_DAILY
from src.estimators import compute_all_estimators
from src.aggregation import compute_bias_rmse
from src.plotting import MAIN_ESTIMATORS, ESTIMATOR_COLORS
from config.params import LAYOUTS_RANDOM, N_REPS, RHO_GRID, SIGMA_ZETA_CORR, K_CORR, N_CORR


def _run_one_rep_corr(
    layout: str,
    rho: float,
    rep: int,
    seed: int,
) -> List[Dict]:
    """Run single replication for exp 4."""
    rng = np.random.default_rng(seed)

    zeta_ann = generate_zeta(K_CORR, SIGMA_ZETA_CORR, layout, rng)
    zeta_daily = zeta_ann * ANN_TO_DAILY

    returns = simulate_correlated_returns(N_CORR, zeta_daily, rho, rng)
    hat_zeta = compute_sample_sharpe(returns)

    hat_sorted, true_sorted = sort_and_align(hat_zeta, zeta_daily)
    truth_selected = float(true_sorted[-1])

    estimates = compute_all_estimators(hat_sorted, N_CORR)

    rows = []
    for est_name, est_val in estimates.items():
        rows.append({
            'exp': 'exp4',
            'layout': layout,
            'k': K_CORR,
            'n': N_CORR,
            'sigma_zeta': SIGMA_ZETA_CORR,
            'rho': rho,
            'rep': rep,
            'truth_selected': truth_selected,
            'estimator_name': est_name,
            'estimate': est_val,
        })
    return rows


def run_exp4(n_jobs: int = -1, results_dir: str = '/workspace/project/results') -> pd.DataFrame:
    """Run experiment 4."""
    os.makedirs(results_dir, exist_ok=True)

    tasks = [
        (layout, rho, rep)
        for layout in LAYOUTS_RANDOM
        for rho in RHO_GRID
        for rep in range(N_REPS)
    ]

    print(f'Exp 4: {len(tasks)} replications')

    results = Parallel(n_jobs=n_jobs, verbose=5, backend='loky')(
        delayed(_run_one_rep_corr)(layout, rho, rep, seed=int(2e7) + idx)
        for idx, (layout, rho, rep) in enumerate(tasks)
    )

    all_rows = [row for rows in results for row in rows]
    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(results_dir, 'exp4_raw.parquet'), index=False)

    # Compute metrics
    group_cols = ['layout', 'rho']
    metrics_df = compute_bias_rmse(df, group_cols)
    metrics_df.to_csv(os.path.join(results_dir, 'exp4_metrics.csv'), index=False)

    # Plot bias/RMSE vs rho, faceted by layout
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for metric in ['bias', 'rmse']:
        fig, axes = plt.subplots(1, len(LAYOUTS_RANDOM), figsize=(14, 4), sharey=False)
        for ax, layout in zip(axes, LAYOUTS_RANDOM):
            subset = metrics_df[metrics_df['layout'] == layout]
            for est in MAIN_ESTIMATORS:
                est_data = subset[subset['estimator_name'] == est]
                if est_data.empty:
                    continue
                ax.plot(est_data['rho'], est_data[metric],
                        label=est, color=ESTIMATOR_COLORS.get(est, 'black'),
                        linewidth=1.5, marker='o', markersize=4)
            ax.axhline(0, color='black', linestyle='--', linewidth=0.7, alpha=0.5)
            ax.set_title(f'layout={layout}', fontsize=9)
            ax.set_xlabel('rho', fontsize=8)
            ax.set_ylabel(metric, fontsize=8)
            ax.grid(True, alpha=0.3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8,
                   bbox_to_anchor=(0.5, -0.05))
        fig.suptitle(f'Exp4: {metric.capitalize()} vs rho (sigma_zeta=0.5, k=100, n=1008)', fontsize=10)
        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.savefig(os.path.join(results_dir, f'exp4_{metric}_vs_rho.png'), dpi=120, bbox_inches='tight')
        plt.close()

    print('Exp 4 complete.')
    return df


if __name__ == '__main__':
    run_exp4(n_jobs=-1)
