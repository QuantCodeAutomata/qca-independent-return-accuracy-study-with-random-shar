"""Exp 1: Independent-return accuracy study with random Sharpe-ratio layouts."""
import sys
sys.path.insert(0, '/workspace/project')

import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from typing import List, Dict

from src.simulation import generate_zeta, simulate_independent_returns, compute_sample_sharpe, sort_and_align, ANN_TO_DAILY
from src.estimators import compute_all_estimators
from src.aggregation import compute_bias_rmse, compute_regret, ESTIMATOR_NAMES
from src.plotting import plot_bias_rmse_vs_sigma, plot_regret_cdf, MAIN_ESTIMATORS
from config.params import LAYOUTS_RANDOM, K_GRID, N_GRID, SIGMA_ZETA_GRID, N_REPS


def _run_one_rep(
    layout: str,
    k: int,
    n: int,
    sigma_zeta: float,
    rep: int,
    base_seed: int,
) -> List[Dict]:
    """Run a single replication and return list of rows (one per estimator)."""
    rng = np.random.default_rng(base_seed + rep)

    # Generate true zeta (annualized)
    zeta_ann = generate_zeta(k, sigma_zeta, layout, rng)
    zeta_daily = zeta_ann * ANN_TO_DAILY

    # Simulate returns
    returns = simulate_independent_returns(n, zeta_daily, rng)
    hat_zeta = compute_sample_sharpe(returns)

    # Sort and align
    hat_sorted, true_sorted = sort_and_align(hat_zeta, zeta_daily)
    truth_selected = float(true_sorted[-1])

    # Compute estimators (in daily units)
    estimates = compute_all_estimators(hat_sorted, n)

    rows = []
    for est_name, est_val in estimates.items():
        rows.append({
            'exp': 'exp1',
            'layout': layout,
            'k': k,
            'n': n,
            'sigma_zeta': sigma_zeta,
            'rep': rep,
            'truth_selected': truth_selected,
            'estimator_name': est_name,
            'estimate': est_val,
        })
    return rows


def run_exp1(n_jobs: int = -1, results_dir: str = '/workspace/project/results') -> pd.DataFrame:
    """Run experiment 1 and save results."""
    os.makedirs(results_dir, exist_ok=True)

    all_rows = []
    base_seed = 42

    tasks = [
        (layout, k, n, sigma_zeta, rep)
        for layout in LAYOUTS_RANDOM
        for k in K_GRID
        for n in N_GRID
        for sigma_zeta in SIGMA_ZETA_GRID
        for rep in range(N_REPS)
    ]

    print(f'Exp 1: {len(tasks)} replications across {len(LAYOUTS_RANDOM)} layouts x {len(K_GRID)} k x {len(N_GRID)} n x {len(SIGMA_ZETA_GRID)} sigma')

    results = Parallel(n_jobs=n_jobs, verbose=5, backend='loky')(
        delayed(_run_one_rep)(layout, k, n, sigma_zeta, rep, base_seed * (idx + 1))
        for idx, (layout, k, n, sigma_zeta, rep) in enumerate(tasks)
    )

    for rows in results:
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(results_dir, 'exp1_raw.parquet'), index=False)
    print(f'Saved {len(df)} rows to exp1_raw.parquet')

    # Compute bias and RMSE
    group_cols = ['layout', 'k', 'n', 'sigma_zeta']
    metrics_df = compute_bias_rmse(df, group_cols)
    metrics_df.to_csv(os.path.join(results_dir, 'exp1_metrics.csv'), index=False)

    # Compute regret across all settings
    regret_df = compute_regret(metrics_df, group_cols)
    regret_df.to_csv(os.path.join(results_dir, 'exp1_regret.csv'), index=False)

    # === Plots ===
    # Bias vs sigma_zeta, fixing n=1008, facet by layout x k
    mask = metrics_df['n'] == 1008
    plot_bias_rmse_vs_sigma(
        metrics_df[mask], 'bias',
        facet_row='layout', facet_col='k',
        x_col='sigma_zeta', estimators=MAIN_ESTIMATORS,
        title='Exp1: Bias vs sigma_zeta (n=1008)',
        save_path=os.path.join(results_dir, 'exp1_bias_vs_sigma_n1008.png'),
    )

    # RMSE vs sigma_zeta, fixing n=1008, facet by layout x k
    plot_bias_rmse_vs_sigma(
        metrics_df[mask], 'rmse',
        facet_row='layout', facet_col='k',
        x_col='sigma_zeta', estimators=MAIN_ESTIMATORS,
        title='Exp1: RMSE vs sigma_zeta (n=1008)',
        save_path=os.path.join(results_dir, 'exp1_rmse_vs_sigma_n1008.png'),
    )

    # Bias vs sigma_zeta, fixing k=100, facet by layout x n
    mask2 = metrics_df['k'] == 100
    plot_bias_rmse_vs_sigma(
        metrics_df[mask2], 'bias',
        facet_row='layout', facet_col='n',
        x_col='sigma_zeta', estimators=MAIN_ESTIMATORS,
        title='Exp1: Bias vs sigma_zeta (k=100)',
        save_path=os.path.join(results_dir, 'exp1_bias_vs_sigma_k100.png'),
    )

    # RMSE vs sigma_zeta, fixing k=100, facet by layout x n
    plot_bias_rmse_vs_sigma(
        metrics_df[mask2], 'rmse',
        facet_row='layout', facet_col='n',
        x_col='sigma_zeta', estimators=MAIN_ESTIMATORS,
        title='Exp1: RMSE vs sigma_zeta (k=100)',
        save_path=os.path.join(results_dir, 'exp1_rmse_vs_sigma_k100.png'),
    )

    # Regret CDF faceted by layout
    plot_regret_cdf(
        regret_df, 'layout', MAIN_ESTIMATORS,
        title='Exp1: Performance-Profile Regret CDFs',
        save_path=os.path.join(results_dir, 'exp1_regret_cdf.png'),
    )

    print('Exp 1 complete.')
    return df


if __name__ == '__main__':
    run_exp1(n_jobs=-1)
