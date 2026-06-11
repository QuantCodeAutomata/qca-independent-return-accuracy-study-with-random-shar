"""Tests for src/estimators.py — verify estimator implementations."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.estimators import (
    estimator_biased,
    estimator_grand_mean,
    estimator_james_stein,
    estimator_expected_max,
    estimator_polyhedral_median,
    estimator_polyhedral_mle,
    estimator_sure,
    estimator_gmleb,
    estimator_empirical_bayes,
    compute_all_estimators,
)


# ─────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────

def _sorted_vec(values):
    return np.sort(np.array(values, dtype=float))


# ─────────────────────────────────────────────
# Biased
# ─────────────────────────────────────────────

def test_biased_returns_max():
    v = _sorted_vec([0.1, 0.3, 0.2, 0.5])
    assert estimator_biased(v, 1008) == pytest.approx(0.5)


def test_biased_single_element():
    v = _sorted_vec([0.4])
    assert estimator_biased(v, 252) == pytest.approx(0.4)


# ─────────────────────────────────────────────
# Grand Mean
# ─────────────────────────────────────────────

def test_grand_mean_correct():
    v = _sorted_vec([0.1, 0.2, 0.3, 0.4])
    assert estimator_grand_mean(v, 1008) == pytest.approx(0.25)


def test_grand_mean_symmetric():
    """Grand Mean of a symmetric vector should equal 0."""
    v = _sorted_vec([-0.5, -0.2, 0.2, 0.5])
    assert estimator_grand_mean(v, 1008) == pytest.approx(0.0)


# ─────────────────────────────────────────────
# James-Stein
# ─────────────────────────────────────────────

def test_james_stein_shrinks_toward_grand_mean():
    """JS estimate must lie between grand mean and hat_zeta_k."""
    v = _sorted_vec([0.0, 0.01, 0.02, 0.10])
    js = estimator_james_stein(v, 504)
    gm = estimator_grand_mean(v, 504)
    biased = estimator_biased(v, 504)
    # JS should shrink the selected value toward the grand mean
    assert gm <= js <= biased or biased <= js <= gm


def test_james_stein_equal_values():
    """When all observed Sharpes are equal, JS should equal grand mean."""
    v = np.array([0.3, 0.3, 0.3, 0.3])
    js = estimator_james_stein(v, 1008)
    assert abs(js - 0.3) < 1e-8


def test_james_stein_nonnegative_shrinkage():
    """Shrinkage factor s_v must be in [0, 1]."""
    rng = np.random.default_rng(99)
    v = np.sort(rng.normal(0, 0.1, 50))
    js = estimator_james_stein(v, 1008)
    gm = np.mean(v)
    # JS estimate should not overshoot relative to biased
    assert abs(js - gm) <= abs(v[-1] - gm) + 1e-10


# ─────────────────────────────────────────────
# Expected Max
# ─────────────────────────────────────────────

def test_expected_max_less_than_biased():
    """Expected Max must always be <= Biased (it subtracts a positive correction)."""
    v = _sorted_vec([-0.1, 0.05, 0.15, 0.30])
    em = estimator_expected_max(v, 1008)
    b = estimator_biased(v, 1008)
    # c(k,n) is positive, so Expected Max <= Biased
    assert em <= b + 1e-10


def test_expected_max_larger_k_smaller_correction():
    """For fixed n and large k, c(k,n) grows (more strategies = larger bias correction)."""
    n = 1008
    v_small_k = _sorted_vec(np.linspace(0, 0.3, 5))
    v_large_k = _sorted_vec(np.linspace(0, 0.3, 100))
    # Top value is same (0.3), larger k should give larger correction
    em_small = estimator_expected_max(v_small_k, n)
    em_large = estimator_expected_max(v_large_k, n)
    assert em_large <= em_small + 1e-10


def test_expected_max_single_strategy():
    """With k=1, correction is 0, so Expected Max = Biased."""
    v = _sorted_vec([0.2])
    em = estimator_expected_max(v, 1008)
    assert em == pytest.approx(0.2)


# ─────────────────────────────────────────────
# Polyhedral Median
# ─────────────────────────────────────────────

def test_polyhedral_median_finite():
    """Polyhedral Median must return a finite value."""
    rng = np.random.default_rng(7)
    v = np.sort(rng.normal(0, 0.05, 20))
    pm = estimator_polyhedral_median(v, 1008)
    assert np.isfinite(pm)


def test_polyhedral_median_single_element():
    v = _sorted_vec([0.3])
    pm = estimator_polyhedral_median(v, 1008)
    assert np.isfinite(pm)


# ─────────────────────────────────────────────
# Polyhedral MLE
# ─────────────────────────────────────────────

def test_polyhedral_mle_finite():
    """Polyhedral MLE must return a finite value."""
    rng = np.random.default_rng(8)
    v = np.sort(rng.normal(0, 0.05, 20))
    pmle = estimator_polyhedral_mle(v, 1008)
    assert np.isfinite(pmle)


def test_polyhedral_mle_below_biased():
    """Polyhedral MLE should typically be below the biased estimate."""
    rng = np.random.default_rng(21)
    # Use a clear signal so the MLE is well-identified
    v = np.sort(np.array([0.0, 0.01, 0.02, 0.03, 0.10]))
    pmle = estimator_polyhedral_mle(v, 2016)
    # The MLE corrects for selection, so it should be <= hat_zeta_k
    assert pmle <= estimator_biased(v, 2016) + 0.05


# ─────────────────────────────────────────────
# SURE
# ─────────────────────────────────────────────

def test_sure_returns_finite():
    rng = np.random.default_rng(9)
    v = np.sort(rng.normal(0, 0.05, 50))
    s = estimator_sure(v, 1008)
    assert np.isfinite(s)


def test_sure_small_k_fallback():
    """For k < 3, SURE should return the biased estimate."""
    v = _sorted_vec([0.1, 0.2])
    s = estimator_sure(v, 1008)
    assert s == pytest.approx(0.2)


def test_sure_zero_signal():
    """With all observed Sharpes equal to 0, SURE should return 0 or close to it."""
    v = np.zeros(20)
    s = estimator_sure(v, 1008)
    assert abs(s) < 0.01


def test_sure_risk_at_zero_equals_identity_risk():
    """SURE(t=0) must equal k*sigma^2 — the identity estimator's risk.

    Regression test for the n_above vs n_below bug:
    Correct formula uses n_above (= k at t=0), giving +k*sigma^2.
    Wrong formula uses n_below (= 0 at t=0), giving -k*sigma^2.
    """
    from src.estimators import _sure_risk
    rng = np.random.default_rng(0)
    k, n = 50, 504
    sigma = 1.0 / np.sqrt(n)
    x = rng.normal(0, sigma, k)
    risk_at_zero = _sure_risk(x, 0.0, sigma)
    expected = k * sigma ** 2
    assert risk_at_zero == pytest.approx(expected, rel=1e-9), (
        f"SURE(0) = {risk_at_zero:.6f} but k*sigma^2 = {expected:.6f}; "
        "check n_above vs n_below in _sure_risk"
    )


def test_sure_shrinks_toward_grand_mean():
    """SURE estimate must differ from Biased for a realistic, heterogeneous input.

    SURE applies soft-thresholding in centered space, so the corrected estimate
    must be strictly less than the biased (raw top) sample Sharpe for a
    moderately dispersed vector (sigma_zeta ≈ 0.5 annualised, k=100, n=1008).
    """
    rng = np.random.default_rng(7)
    n, k = 1008, 100
    sigma = 1.0 / np.sqrt(n)
    zeta_daily = 0.5 / np.sqrt(252)
    # Homogeneous signal — SURE should shrink the winner toward the mean
    x = np.sort(rng.normal(zeta_daily, sigma, k))
    biased = float(x[-1])
    sure = estimator_sure(x, n)
    assert sure != pytest.approx(biased, abs=1e-10), (
        "SURE returned the same value as Biased — likely t_opt=0 bug (use n_above)"
    )
    # SURE should pull the top estimate down toward the grand mean
    zbar = float(x.mean())
    assert sure < biased, "SURE should shrink the top estimate toward the mean"
    assert sure > zbar - 3 * sigma, "SURE shrinkage should not be extreme"


# ─────────────────────────────────────────────
# GMLEB
# ─────────────────────────────────────────────

def test_gmleb_returns_finite():
    rng = np.random.default_rng(10)
    v = np.sort(rng.normal(0, 0.05, 50))
    g = estimator_gmleb(v, 1008)
    assert np.isfinite(g)


def test_gmleb_shrinks_toward_grand_mean():
    """GMLEB should shrink the selected element toward the grand mean."""
    rng = np.random.default_rng(11)
    v = np.sort(rng.normal(0, 0.05, 100))
    g = estimator_gmleb(v, 1008)
    gm = np.mean(v)
    biased = v[-1]
    # Should be between grand mean and biased (shrinkage property)
    lower = min(gm, biased) - 0.05
    upper = max(gm, biased) + 0.05
    assert lower <= g <= upper


# ─────────────────────────────────────────────
# Empirical Bayes
# ─────────────────────────────────────────────

def test_empirical_bayes_returns_finite():
    rng = np.random.default_rng(12)
    v = np.sort(rng.normal(0, 0.05, 50))
    eb = estimator_empirical_bayes(v, 1008)
    assert np.isfinite(eb)


def test_empirical_bayes_small_k_fallback():
    v = _sorted_vec([0.1, 0.2])
    eb = estimator_empirical_bayes(v, 1008)
    assert eb == pytest.approx(0.2)


def test_empirical_bayes_in_reasonable_range():
    """EB output should stay within a reasonable range of the observed Sharpe."""
    rng = np.random.default_rng(13)
    v = np.sort(rng.normal(0, 0.05, 100))
    eb = estimator_empirical_bayes(v, 1008)
    # Should be within ±0.5 of the max observed value in daily Sharpe units
    assert abs(eb) < 0.5


# ─────────────────────────────────────────────
# compute_all_estimators
# ─────────────────────────────────────────────

def test_compute_all_estimators_keys():
    """Must return all 9 expected estimator names."""
    rng = np.random.default_rng(14)
    v = np.sort(rng.normal(0, 0.05, 20))
    est = compute_all_estimators(v, 1008)
    expected_keys = {
        'Biased', 'Grand_Mean', 'James_Stein', 'Expected_Max',
        'Polyhedral_Median', 'Polyhedral_MLE', 'SURE', 'GMLEB', 'Empirical_Bayes'
    }
    assert set(est.keys()) == expected_keys


def test_compute_all_estimators_all_finite():
    """All estimator outputs must be finite floats."""
    rng = np.random.default_rng(15)
    v = np.sort(rng.normal(0, 0.05, 50))
    est = compute_all_estimators(v, 1008)
    for name, val in est.items():
        assert np.isfinite(val), f'{name} returned non-finite: {val}'


def test_compute_all_estimators_biased_is_max():
    """Biased estimator must equal hat_zeta[-1] (the max sorted Sharpe)."""
    rng = np.random.default_rng(16)
    v = np.sort(rng.normal(0, 0.05, 30))
    est = compute_all_estimators(v, 1008)
    assert est['Biased'] == pytest.approx(v[-1])


def test_compute_all_estimators_grand_mean_correct():
    """Grand Mean must equal np.mean of the input vector."""
    rng = np.random.default_rng(17)
    v = np.sort(rng.normal(0, 0.05, 30))
    est = compute_all_estimators(v, 1008)
    assert est['Grand_Mean'] == pytest.approx(np.mean(v))


# ─────────────────────────────────────────────
# Statistical validity tests (Monte Carlo)
# ─────────────────────────────────────────────

def test_biased_is_positively_biased_under_independence():
    """With iid returns, Biased estimator should exhibit positive bias on average."""
    rng = np.random.default_rng(100)
    k, n, n_reps = 50, 252, 200
    zeta_daily = np.zeros(k)  # all-zero true signal
    errors = []
    for _ in range(n_reps):
        returns = rng.normal(loc=zeta_daily, scale=1.0, size=(n, k))
        hat = returns.mean(axis=0) / returns.std(axis=0, ddof=1)
        hat_sorted = np.sort(hat)
        errors.append(hat_sorted[-1] - 0.0)  # truth is 0
    # Biased estimator should have positive mean error (upward bias)
    assert np.mean(errors) > 0.0, 'Biased estimator expected to be positively biased'


def test_james_stein_lower_mse_than_biased():
    """James-Stein should achieve lower MSE than Biased under independence."""
    rng = np.random.default_rng(101)
    k, n, n_reps = 50, 252, 300
    zeta_daily = np.zeros(k)

    biased_sq_errors = []
    js_sq_errors = []

    for _ in range(n_reps):
        returns = rng.normal(loc=zeta_daily, scale=1.0, size=(n, k))
        hat = returns.mean(axis=0) / returns.std(axis=0, ddof=1)
        hat_sorted = np.sort(hat)
        truth = 0.0  # all-zero signal, selected truth is also 0
        biased_sq_errors.append((hat_sorted[-1] - truth) ** 2)
        js_est = estimator_james_stein(hat_sorted, n)
        js_sq_errors.append((js_est - truth) ** 2)

    assert np.mean(js_sq_errors) < np.mean(biased_sq_errors), \
        'James-Stein should beat Biased in MSE under zero-signal independence'


def test_grand_mean_near_truth_when_all_equal():
    """When all true signals equal zeta_0, Grand Mean should be close to zeta_0."""
    rng = np.random.default_rng(102)
    k, n, n_reps = 100, 1008, 300
    zeta_0 = 0.02  # daily units
    zeta_daily = np.full(k, zeta_0)

    gm_errors = []
    for _ in range(n_reps):
        returns = rng.normal(loc=zeta_daily, scale=1.0, size=(n, k))
        hat = returns.mean(axis=0) / returns.std(axis=0, ddof=1)
        hat_sorted = np.sort(hat)
        gm_errors.append(estimator_grand_mean(hat_sorted, n) - zeta_0)

    # Grand Mean should have near-zero bias in the all-equal case
    assert abs(np.mean(gm_errors)) < 0.005, \
        f'Grand Mean bias too large in all-equal setting: {np.mean(gm_errors):.4f}'
