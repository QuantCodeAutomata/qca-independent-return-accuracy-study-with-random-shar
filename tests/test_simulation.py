"""Tests for src/simulation.py — verify data generation methodology."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.simulation import (
    generate_zeta,
    generate_fixed_zeta,
    simulate_independent_returns,
    simulate_correlated_returns,
    compute_sample_sharpe,
    sort_and_align,
    ANN_TO_DAILY,
)


# ─────────────────────────────────────────────
# ANN_TO_DAILY constant
# ─────────────────────────────────────────────

def test_ann_to_daily_value():
    """ANN_TO_DAILY must equal 1/sqrt(252) exactly."""
    assert abs(ANN_TO_DAILY - 1.0 / np.sqrt(252)) < 1e-12


# ─────────────────────────────────────────────
# generate_zeta — random layouts
# ─────────────────────────────────────────────

def test_generate_zeta_gaussian_shape():
    rng = np.random.default_rng(0)
    z = generate_zeta(100, 0.5, 'gaussian', rng)
    assert z.shape == (100,)


def test_generate_zeta_gaussian_zero_sigma():
    """With sigma_zeta=0 all elements should be 0."""
    rng = np.random.default_rng(1)
    z = generate_zeta(50, 0.0, 'gaussian', rng)
    assert np.allclose(z, 0.0)


def test_generate_zeta_uniform_bounds():
    """Uniform layout must respect [-sqrt(3)*sigma, sqrt(3)*sigma] bounds."""
    rng = np.random.default_rng(2)
    sigma = 0.7
    bound = np.sqrt(3) * sigma
    z = generate_zeta(10000, sigma, 'uniform', rng)
    assert z.min() >= -bound - 1e-10
    assert z.max() <= bound + 1e-10


def test_generate_zeta_bimodal_values():
    """Bimodal layout must contain only ±sigma_zeta."""
    rng = np.random.default_rng(3)
    sigma = 0.5
    z = generate_zeta(1000, sigma, 'bimodal', rng)
    assert set(np.round(np.unique(z), 8)).issubset({round(sigma, 8), round(-sigma, 8)})


def test_generate_zeta_invalid_layout():
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError):
        generate_zeta(10, 0.5, 'bad_layout', rng)


# ─────────────────────────────────────────────
# generate_fixed_zeta — deterministic layouts
# ─────────────────────────────────────────────

def test_fixed_zeta_all_good():
    """all_good: every element equals zeta_0."""
    z = generate_fixed_zeta(100, 1.0, 'all_good')
    assert np.allclose(z, 1.0)


def test_fixed_zeta_one_good():
    """one_good: exactly 1 positive element, rest negative."""
    z = generate_fixed_zeta(100, 1.0, 'one_good')
    assert np.sum(z > 0) == 1
    assert np.sum(z < 0) == 99


def test_fixed_zeta_two_good():
    """two_good: exactly 2 positive elements, rest negative."""
    z = generate_fixed_zeta(100, 1.0, 'two_good')
    assert np.sum(z > 0) == 2
    assert np.sum(z < 0) == 98


def test_fixed_zeta_invalid_layout():
    with pytest.raises(ValueError):
        generate_fixed_zeta(10, 1.0, 'bad_layout')


# ─────────────────────────────────────────────
# simulate_independent_returns
# ─────────────────────────────────────────────

def test_simulate_independent_returns_shape():
    rng = np.random.default_rng(5)
    returns = simulate_independent_returns(252, np.zeros(50), rng)
    assert returns.shape == (252, 50)


def test_simulate_independent_returns_mean():
    """With large n, column means should be close to their respective zeta_daily."""
    rng = np.random.default_rng(6)
    zeta = np.array([-0.03, 0.0, 0.03])
    returns = simulate_independent_returns(10000, zeta, rng)
    col_means = returns.mean(axis=0)
    assert np.allclose(col_means, zeta, atol=0.05)


def test_simulate_independent_returns_variance():
    """Column variances should be approximately 1 (unit variance)."""
    rng = np.random.default_rng(7)
    returns = simulate_independent_returns(10000, np.zeros(10), rng)
    col_vars = returns.var(axis=0, ddof=1)
    assert np.allclose(col_vars, 1.0, atol=0.05)


# ─────────────────────────────────────────────
# simulate_correlated_returns
# ─────────────────────────────────────────────

def test_simulate_correlated_returns_shape():
    rng = np.random.default_rng(8)
    returns = simulate_correlated_returns(252, np.zeros(10), 0.5, rng)
    assert returns.shape == (252, 10)


def test_simulate_correlated_returns_unit_variance():
    """Marginal variances should be approximately 1 regardless of rho."""
    rng = np.random.default_rng(9)
    returns = simulate_correlated_returns(20000, np.zeros(20), 0.7, rng)
    col_vars = returns.var(axis=0, ddof=1)
    assert np.allclose(col_vars, 1.0, atol=0.05)


def test_simulate_correlated_returns_correlation():
    """Average pairwise correlation should be approximately rho."""
    rng = np.random.default_rng(10)
    rho = 0.5
    k = 10
    returns = simulate_correlated_returns(100000, np.zeros(k), rho, rng)
    corr_mat = np.corrcoef(returns.T)
    # Average off-diagonal correlation
    mask = ~np.eye(k, dtype=bool)
    avg_corr = corr_mat[mask].mean()
    assert abs(avg_corr - rho) < 0.03


def test_simulate_correlated_rho_zero_independence():
    """rho=0 should behave like independent (near-zero pairwise correlation)."""
    rng = np.random.default_rng(11)
    returns = simulate_correlated_returns(50000, np.zeros(5), 0.0, rng)
    corr_mat = np.corrcoef(returns.T)
    mask = ~np.eye(5, dtype=bool)
    avg_corr = abs(corr_mat[mask]).mean()
    assert avg_corr < 0.05


# ─────────────────────────────────────────────
# compute_sample_sharpe
# ─────────────────────────────────────────────

def test_compute_sample_sharpe_shape():
    rng = np.random.default_rng(12)
    returns = rng.normal(0, 1, size=(500, 20))
    sr = compute_sample_sharpe(returns)
    assert sr.shape == (20,)


def test_compute_sample_sharpe_correct_calculation():
    """Verify Sharpe = mean/std(ddof=1) for a single deterministic column."""
    data = np.array([[1.0], [2.0], [3.0]])
    sr = compute_sample_sharpe(data)
    expected = np.mean([1, 2, 3]) / np.std([1, 2, 3], ddof=1)
    assert abs(sr[0] - expected) < 1e-10


def test_compute_sample_sharpe_zero_std_guard():
    """Constant returns should not cause division by zero."""
    data = np.ones((100, 5))
    sr = compute_sample_sharpe(data)
    assert np.all(np.isfinite(sr))


# ─────────────────────────────────────────────
# sort_and_align
# ─────────────────────────────────────────────

def test_sort_and_align_ascending_order():
    hat_zeta = np.array([0.3, 0.1, 0.5, 0.2])
    true_zeta = np.array([0.1, 0.05, 0.2, 0.08])
    sorted_hat, sorted_true = sort_and_align(hat_zeta, true_zeta)
    assert np.all(sorted_hat[:-1] <= sorted_hat[1:])


def test_sort_and_align_permutation_consistency():
    """True zeta must be permuted by the same ordering as hat_zeta."""
    hat_zeta = np.array([0.3, 0.1, 0.5, 0.2])
    true_zeta = np.array([0.1, 0.05, 0.2, 0.08])
    sorted_hat, sorted_true = sort_and_align(hat_zeta, true_zeta)
    # The minimum observed Sharpe should align with its original true zeta
    orig_min_idx = np.argmin(hat_zeta)  # index 1
    assert abs(sorted_true[0] - true_zeta[orig_min_idx]) < 1e-12


def test_sort_and_align_selected_is_last():
    """After sorting, hat_zeta[-1] must be the argmax of the original vector."""
    hat_zeta = np.array([0.3, 0.1, 0.5, 0.2])
    true_zeta = np.array([0.1, 0.05, 0.2, 0.08])
    sorted_hat, sorted_true = sort_and_align(hat_zeta, true_zeta)
    assert abs(sorted_hat[-1] - hat_zeta.max()) < 1e-12
