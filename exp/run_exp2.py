"""Exp 2: Independent-return accuracy study with fixed Sharpe-ratio layouts."""
import sys
sys.path.insert(0, '/workspace/project')

import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from typing import List, Dict

from src.simulation import generate_fixed_zeta, simulate_independent_returns, compute_sample_sharpe, sort_and_align, ANN_TO_DAILY
from src.estimators import compute_all_estimators
from src.aggregation import compute_bias_rmse, ESTIMATOR_NAMES
from src.plotting import plot_bias_rmse_vs_sigma, MAIN_ESTIMATORS
from config.params import LAYOUTS_FIXED, N_REPS, ZETA_0_GRID

K_FIXED = 100
N_FIXED = 1008


def _run_one_rep_fixed(
    layout: str,
    k: int,
    n: int,
    zeta_0: float,
    rep: int,
    seed: int,
) -> List[Dict]:
    """Run a single replication for fixed layouts."""
    rng = np.random.default_rng(seed)

    # Generate deterministic zeta (annualized)
    zeta_ann = generate_fixed_zeta(k, zeta_0, layout)
    zeta_daily = zeta_ann * ANN_TO_DAILY

    # Simulate returns
    returns = simulate_independent_returns(n, zeta_daily, rng)
    hat_zeta = compute_sample_sharpe(returns)

    # Sort and align
    hat_sorted, true_sorted = sort_and_align(hat_zeta, zeta_daily)
    truth_selected = float(true_sorted[-1])

    # Compute estimators
    estimates = compute_all_estimators(hat_sorted, n)

    rows = []
    for est_name, est_val in estimates.items():
        rows.append({
            'exp': 'exp2',
            'layout': layout,
            'k': k,
            'n': n,
            'zeta_0': zeta_0,
            'rep': rep,
            'truth_selected': truth_selected,
            'estimator_name': est_name,
            'estimate': est_val,
        })
    return rows


def run_exp2(n_jobs: int = -1, results_dir: str = '/workspace/project/results') -> pd.DataFrame:
    """Run experiment 2 and save results."""
    os.makedirs(results_dir, exist_ok=True)

    all_rows = []

    tasks = [
        (layout, K_FIXED, N_FIXED, zeta_0, rep)
        for layout in LAYOUTS_FIXED
        for zeta_0 in ZETA_0_GRID
        for rep in range(N_REPS)
    ]

    print(f'Exp 2: {len(tasks)} replications')

    results = Parallel(n_jobs=n_jobs, verbose=5, backend='loky')(
        delayed(_run_one_rep_fixed)(
            layout, K_FIXED, N_FIXED, zeta_0, rep,
            seed=int(1e7) + idx
        )
        for idx, (layout, K_FIXED, N_FIXED, zeta_0, rep) in enumerate(tasks)
    )

    for rows in results:
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(results_dir, 'exp2_raw.parquet'), index=False)
    print(f'Saved {len(df)} rows')

    # Metrics
    group_cols = ['layout', 'zeta_0']
    metrics_df = compute_bias_rmse(df, group_cols)
    metrics_df.to_csv(os.path.join(results_dir, 'exp2_metrics.csv'), index=False)

    # Bias vs zeta_0 for each fixed layout
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.plotting import ESTIMATOR_COLORS

    for metric in ['bias', 'rmse']:
        fig, axes = plt.subplots(1, len(LAYOUTS_FIXED), figsize=(14, 4), sharey=False)
        for ax, layout in zip(axes, LAYOUTS_FIXED):
            subset = metrics_df[metrics_df['layout'] == layout]
            for est in MAIN_ESTIMATORS:
                est_data = subset[subset['estimator_name'] == est]
                if est_data.empty:
                    continue
                ax.plot(est_data['zeta_0'], est_data[metric],
                        label=est, color=ESTIMATOR_COLORS.get(est, 'black'),
                        linewidth=1.5, marker='o', markersize=4)
            ax.axhline(0, color='black', linestyle='--', linewidth=0.7, alpha=0.5)
            ax.set_title(layout, fontsize=9)
            ax.set_xlabel('zeta_0 (annualized)', fontsize=8)
            ax.set_ylabel(metric, fontsize=8)
            ax.grid(True, alpha=0.3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8,
                   bbox_to_anchor=(0.5, -0.05))
        fig.suptitle(f'Exp2: {metric.capitalize()} vs zeta_0 (fixed layouts, k=100, n=1008)', fontsize=10)
        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.savefig(os.path.join(results_dir, f'exp2_{metric}_vs_zeta0.png'), dpi=120, bbox_inches='tight')
        plt.close()

    print('Exp 2 complete.')
    return df


if __name__ == '__main__':
    run_exp2(n_jobs=-1)
