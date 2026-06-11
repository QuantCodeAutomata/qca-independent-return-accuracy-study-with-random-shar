"""Exp 3: Independent-return ranking study across heterogeneous simulation corners."""
import sys
sys.path.insert(0, '/workspace/project')

import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from typing import List, Dict

from src.simulation import generate_zeta, simulate_independent_returns, compute_sample_sharpe, sort_and_align, ANN_TO_DAILY
from src.estimators import compute_all_estimators
from src.aggregation import compute_rank_correlations, ESTIMATOR_NAMES
from src.plotting import plot_rank_correlation_table
from config.params import LAYOUTS_RANDOM, N_GRID_RANKING, REPS_PER_SETTING, N_CORNERS_IND, K_BINS, SIGMA_BINS


def generate_corners(n_corners: int, seed: int = 999) -> pd.DataFrame:
    """Pre-generate N_CORNERS random parameter corners.

    Each corner has:
      - sigma_zeta: Uniform[0, 1] (annualized)
      - k: log-uniform from 10 to 2500 (rounded to nearest integer, clipped)
    """
    rng = np.random.default_rng(seed)
    sigma_zetas = rng.uniform(0.0, 1.0, size=n_corners)
    log_k = rng.uniform(np.log(10), np.log(2500), size=n_corners)
    ks = np.round(np.exp(log_k)).astype(int)
    ks = np.clip(ks, 10, 2500)
    return pd.DataFrame({'corner_id': np.arange(n_corners), 'sigma_zeta': sigma_zetas, 'k': ks})


def _run_one_setting(
    corner_id: int,
    sigma_zeta: float,
    k: int,
    n: int,
    layout: str,
    rep: int,
    base_seed: int,
) -> Dict:
    """Run one replication for exp 3."""
    seed = base_seed + corner_id * 100000 + LAYOUTS_RANDOM.index(layout) * 10000 + n * 10 + rep
    rng = np.random.default_rng(seed)

    zeta_ann = generate_zeta(k, sigma_zeta, layout, rng)
    zeta_daily = zeta_ann * ANN_TO_DAILY

    returns = simulate_independent_returns(n, zeta_daily, rng)
    hat_zeta = compute_sample_sharpe(returns)

    hat_sorted, true_sorted = sort_and_align(hat_zeta, zeta_daily)
    truth_selected = float(true_sorted[-1])

    estimates = compute_all_estimators(hat_sorted, n)

    row = {
        'corner_id': corner_id,
        'layout': layout,
        'n': n,
        'k': k,
        'sigma_zeta': sigma_zeta,
        'rep': rep,
        'truth_selected': truth_selected,
    }
    row.update(estimates)
    return row


def assign_k_bin(k: int) -> str:
    for lo, hi in K_BINS:
        if lo <= k <= hi:
            return f'{lo}-{hi}'
    return '900+'


def assign_sigma_bin(sigma: float) -> str:
    for lo, hi in SIGMA_BINS:
        if lo <= sigma < hi:
            return f'[{lo},{hi})'
    return f'[{SIGMA_BINS[-1][0]},{SIGMA_BINS[-1][1]})'


def run_exp3(n_jobs: int = -1, results_dir: str = '/workspace/project/results') -> pd.DataFrame:
    """Run experiment 3 and save results."""
    os.makedirs(results_dir, exist_ok=True)
    base_seed = 7777

    # Pre-generate corners
    corners = generate_corners(N_CORNERS_IND, seed=base_seed)
    corners.to_csv(os.path.join(results_dir, 'exp3_corners.csv'), index=False)

    total = N_CORNERS_IND * len(N_GRID_RANKING) * len(LAYOUTS_RANDOM) * REPS_PER_SETTING
    print(f'Exp 3: {total} total replications')

    tasks = [
        (int(row.corner_id), row.sigma_zeta, int(row.k), n, layout, rep)
        for _, row in corners.iterrows()
        for n in N_GRID_RANKING
        for layout in LAYOUTS_RANDOM
        for rep in range(REPS_PER_SETTING)
    ]

    assert len(tasks) == total, f'Expected {total} tasks, got {len(tasks)}'

    rows = Parallel(n_jobs=n_jobs, verbose=5, backend='loky')(
        delayed(_run_one_setting)(cid, sz, k, n, layout, rep, base_seed)
        for cid, sz, k, n, layout, rep in tasks
    )

    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(results_dir, 'exp3_raw.parquet'), index=False)
    print(f'Saved {len(df)} rows (expected {total})')
    assert len(df) == total

    # Add bin columns
    df['k_bin'] = df['k'].apply(assign_k_bin)
    df['sigma_bin'] = df['sigma_zeta'].apply(assign_sigma_bin)

    # Compute overall rank correlations
    est_cols = [c for c in df.columns if c in ESTIMATOR_NAMES]
    overall_results = []
    from scipy import stats
    for est in est_cols:
        tau, _ = stats.kendalltau(df[est].values, df['truth_selected'].values)
        rho, _ = stats.spearmanr(df[est].values, df['truth_selected'].values)
        overall_results.append({'estimator_name': est, 'kendall_tau': tau, 'spearman_rho': rho})

    overall_df = pd.DataFrame(overall_results).sort_values('kendall_tau', ascending=False)
    overall_df.to_csv(os.path.join(results_dir, 'exp3_overall_rank_corr.csv'), index=False)
    print('Overall rank correlations:')
    print(overall_df.to_string(index=False))

    # Grouped by layout
    group_corr_layout = compute_rank_correlations(df, ['layout'])
    group_corr_layout.to_csv(os.path.join(results_dir, 'exp3_rank_corr_by_layout.csv'), index=False)

    # Grouped by n
    group_corr_n = compute_rank_correlations(df, ['n'])
    group_corr_n.to_csv(os.path.join(results_dir, 'exp3_rank_corr_by_n.csv'), index=False)

    # Grouped by k_bin
    group_corr_k = compute_rank_correlations(df, ['k_bin'])
    group_corr_k.to_csv(os.path.join(results_dir, 'exp3_rank_corr_by_kbin.csv'), index=False)

    # Grouped by sigma_bin
    group_corr_s = compute_rank_correlations(df, ['sigma_bin'])
    group_corr_s.to_csv(os.path.join(results_dir, 'exp3_rank_corr_by_sigma.csv'), index=False)

    # Plot overall rank correlation table
    plot_rank_correlation_table(
        overall_df, 'kendall_tau',
        title='Exp3: Overall Kendall Tau (Independent Returns)',
        save_path=os.path.join(results_dir, 'exp3_overall_kendall.png'),
    )
    plot_rank_correlation_table(
        overall_df, 'spearman_rho',
        title='Exp3: Overall Spearman Rho (Independent Returns)',
        save_path=os.path.join(results_dir, 'exp3_overall_spearman.png'),
    )

    print('Exp 3 complete.')
    return df


if __name__ == '__main__':
    run_exp3(n_jobs=-1)
