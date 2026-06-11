"""Tests for src/aggregation.py."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import pytest
from src.aggregation import compute_bias_rmse, compute_regret, compute_rank_correlations


def _make_long_df(n_reps=100, seed=0):
    """Create a small synthetic long-format DataFrame for testing."""
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(n_reps):
        truth = rng.normal(0.02, 0.01)
        for est in ['Biased', 'Grand_Mean', 'James_Stein']:
            rows.append({
                'layout': 'gaussian',
                'k': 100,
                'n': 1008,
                'sigma_zeta': 0.5,
                'rep': rep,
                'truth_selected': truth,
                'estimator_name': est,
                'estimate': truth + rng.normal(0, 0.005),
            })
    return pd.DataFrame(rows)


def test_compute_bias_rmse_columns():
    df = _make_long_df()
    result = compute_bias_rmse(df, ['layout', 'k', 'n', 'sigma_zeta'])
    assert 'bias' in result.columns
    assert 'rmse' in result.columns
    assert 'estimator_name' in result.columns


def test_compute_bias_rmse_values():
    """Bias and RMSE must be finite."""
    df = _make_long_df()
    result = compute_bias_rmse(df, ['layout', 'k', 'n', 'sigma_zeta'])
    assert result['bias'].isna().sum() == 0
    assert result['rmse'].isna().sum() == 0
    assert (result['rmse'] >= 0).all()


def test_compute_bias_rmse_rmse_nonnegative():
    df = _make_long_df()
    result = compute_bias_rmse(df, ['layout'])
    assert (result['rmse'] >= 0).all()


def test_compute_regret_minimum_is_one():
    """Regret = RMSE/min_RMSE; minimum must be 1.0 for at least one estimator per setting."""
    df = _make_long_df()
    br = compute_bias_rmse(df, ['layout', 'k', 'n', 'sigma_zeta'])
    regret_df = compute_regret(br, ['layout', 'k', 'n', 'sigma_zeta'])
    # For each group, minimum regret must be exactly 1.0
    min_regrets = regret_df.groupby(['layout', 'k', 'n', 'sigma_zeta'])['regret'].min()
    assert np.allclose(min_regrets.values, 1.0, atol=1e-8)


def test_compute_regret_all_geq_one():
    df = _make_long_df()
    br = compute_bias_rmse(df, ['layout', 'k', 'n', 'sigma_zeta'])
    regret_df = compute_regret(br, ['layout', 'k', 'n', 'sigma_zeta'])
    assert (regret_df['regret'] >= 1.0 - 1e-8).all()


def test_compute_rank_correlations_columns():
    """compute_rank_correlations should return kendall_tau and spearman_rho columns."""
    rng = np.random.default_rng(5)
    n = 200
    df = pd.DataFrame({
        'layout': ['gaussian'] * n,
        'truth_selected': rng.normal(0, 0.05, n),
        'Biased': rng.normal(0, 0.05, n),
        'Grand_Mean': rng.normal(0, 0.05, n),
        'James_Stein': rng.normal(0, 0.05, n),
    })
    result = compute_rank_correlations(df, ['layout'])
    assert 'kendall_tau' in result.columns
    assert 'spearman_rho' in result.columns


def test_compute_rank_correlations_range():
    """Kendall tau and Spearman rho must lie in [-1, 1]."""
    rng = np.random.default_rng(6)
    n = 500
    df = pd.DataFrame({
        'layout': ['gaussian'] * n,
        'truth_selected': rng.normal(0, 0.05, n),
        'Biased': rng.normal(0, 0.05, n),
        'James_Stein': rng.normal(0, 0.05, n),
    })
    result = compute_rank_correlations(df, ['layout'])
    assert (result['kendall_tau'].between(-1, 1)).all()
    assert (result['spearman_rho'].between(-1, 1)).all()


def test_compute_rank_correlations_perfect_positive():
    """Perfect positive rank: tau = 1.0, rho = 1.0."""
    n = 100
    truth = np.arange(n, dtype=float)
    df = pd.DataFrame({
        'layout': ['g'] * n,
        'truth_selected': truth,
        'Biased': truth + 1.0,   # strictly monotone transform
    })
    result = compute_rank_correlations(df, ['layout'])
    assert abs(result.iloc[0]['kendall_tau'] - 1.0) < 1e-8
    assert abs(result.iloc[0]['spearman_rho'] - 1.0) < 1e-8
