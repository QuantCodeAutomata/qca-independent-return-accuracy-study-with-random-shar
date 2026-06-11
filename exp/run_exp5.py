"""Exp 5: Correlated-return ranking study across heterogeneous simulation corners."""
import sys
sys.path.insert(0, '/workspace/project')

import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from typing import Dict

from src.simulation import generate_zeta, simulate_correlated_returns, compute_sample_sharpe, sort_and_align, ANN_TO_DAILY
from src.estimators import compute_all_estimators
from src.aggregation import compute_rank_correlations, ESTIMATOR_NAMES
from src.plotting import plot_rank_correlation_table
from config.params import LAYOUTS_RANDOM, N_GRID_RANKING, REPS_PER_SETTING, N_CORNERS_CORR, K_BINS, SIGMA_BINS, RHO_BINS


def generate_correlated_corners(n_corners: int, seed: int = 12345) -> pd.DataFrame:
    """Pre-generate N_CORNERS random corners for exp 5.

    Each corner has:
      - sigma_zeta: Uniform[0, 1] annualized
      - k: log-uniform from 10 to 2500
      - rho: Uniform[0, 0.9]
    """
    rng = np.random.default_rng(seed)
    sigma_zetas = rng.uniform(0.0, 1.0, size=n_corners)
    log_k = rng.uniform(np.log(10), np.log(2500), size=n_corners)
    ks = np.round(np.exp(log_k)).astype(int)
    ks = np.clip(ks, 10, 2500)
    rhos = rng.uniform(0.0, 0.9, size=n_corners)
    return pd.DataFrame({
        'corner_id': np.arange(n_corners),
        'sigma_zeta': sigma_zetas,
        'k': ks,
        'rho': rhos,
    })


def _run_one_setting_corr(
    corner_id: int,
    sigma_zeta: float,
    k: int,
    rho: float,
    n: int,
    layout: str,
    rep: int,
    base_seed: int,
) -> Dict:
    """Run one replication for exp 5."""
    seed = base_seed + corner_id * 200000 + LAYOUTS_RANDOM.index(layout) * 20000 + n * 10 + rep
    rng = np.random.default_rng(seed)

    zeta_ann = generate_zeta(k, sigma_zeta, layout, rng)
    zeta_daily = zeta_ann * ANN_TO_DAILY

    returns = simulate_correlated_returns(n, zeta_daily, rho, rng)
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
        'rho': rho,
        'rep': rep,
        'truth_selected': truth_selected,
    }
    row.update(estimates)
    return row


def assign_rho_bin(rho: float) -> str:
    for lo, hi in RHO_BINS:
        if lo <= rho <= hi:
            return f'[{lo},{hi}]'
    return f'[{RHO_BINS[-1][0]},{RHO_BINS[-1][1]}]'


def assign_k_bin(k: int) -> str:
    from config.params import K_BINS
    for lo, hi in K_BINS:
        if lo <= k <= hi:
            return f'{lo}-{hi}'
    return '900+'


def assign_sigma_bin(sigma: float) -> str:
    from config.params import SIGMA_BINS
    for lo, hi in SIGMA_BINS:
        if lo <= sigma < hi:
            return f'[{lo},{hi})'
    return f'[{SIGMA_BINS[-1][0]},{SIGMA_BINS[-1][1]})'


def run_exp5(n_jobs: int = -1, results_dir: str = '/workspace/project/results') -> pd.DataFrame:
    """Run experiment 5 and save results."""
    os.makedirs(results_dir, exist_ok=True)
    base_seed = 54321

    # Pre-generate corners
    corners = generate_correlated_corners(N_CORNERS_CORR, seed=base_seed)
    corners.to_csv(os.path.join(results_dir, 'exp5_corners.csv'), index=False)

    total = N_CORNERS_CORR * len(N_GRID_RANKING) * len(LAYOUTS_RANDOM) * REPS_PER_SETTING
    print(f'Exp 5: {total} total replications')

    tasks = [
        (int(row.corner_id), row.sigma_zeta, int(row.k), row.rho, n, layout, rep)
        for _, row in corners.iterrows()
        for n in N_GRID_RANKING
        for layout in LAYOUTS_RANDOM
        for rep in range(REPS_PER_SETTING)
    ]

    assert len(tasks) == total

    rows = Parallel(n_jobs=n_jobs, verbose=5, backend='loky')(
        delayed(_run_one_setting_corr)(cid, sz, k, rho, n, layout, rep, base_seed)
        for cid, sz, k, rho, n, layout, rep in tasks
    )

    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(results_dir, 'exp5_raw.parquet'), index=False)
    print(f'Saved {len(df)} rows')
    assert len(df) == total

    # Add bin columns
    df['k_bin'] = df['k'].apply(assign_k_bin)
    df['sigma_bin'] = df['sigma_zeta'].apply(assign_sigma_bin)
    df['rho_bin'] = df['rho'].apply(assign_rho_bin)

    # Overall rank correlations
    est_cols = [c for c in df.columns if c in ESTIMATOR_NAMES]
    overall_results = []
    for est in est_cols:
        tau, _ = stats.kendalltau(df[est].values, df['truth_selected'].values)
        rho_corr, _ = stats.spearmanr(df[est].values, df['truth_selected'].values)
        overall_results.append({'estimator_name': est, 'kendall_tau': tau, 'spearman_rho': rho_corr})

    overall_df = pd.DataFrame(overall_results).sort_values('kendall_tau', ascending=False)
    overall_df.to_csv(os.path.join(results_dir, 'exp5_overall_rank_corr.csv'), index=False)
    print('Overall correlated rank correlations:')
    print(overall_df.to_string(index=False))

    # Grouped analyses
    for group_col in ['layout', 'n', 'k_bin', 'sigma_bin', 'rho_bin']:
        grp = compute_rank_correlations(df, [group_col])
        grp.to_csv(os.path.join(results_dir, f'exp5_rank_corr_by_{group_col}.csv'), index=False)

    # Plots
    plot_rank_correlation_table(
        overall_df, 'kendall_tau',
        title='Exp5: Overall Kendall Tau (Correlated Returns)',
        save_path=os.path.join(results_dir, 'exp5_overall_kendall.png'),
    )
    plot_rank_correlation_table(
        overall_df, 'spearman_rho',
        title='Exp5: Overall Spearman Rho (Correlated Returns)',
        save_path=os.path.join(results_dir, 'exp5_overall_spearman.png'),
    )

    print('Exp 5 complete.')
    return df


if __name__ == '__main__':
    run_exp5(n_jobs=-1)
