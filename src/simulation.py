import numpy as np
from typing import Tuple, Optional

ANN_TO_DAILY = 1.0 / np.sqrt(252)  # constant to convert annualized Sharpe to daily

def generate_zeta(
    k: int,
    sigma_zeta: float,
    layout: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate true annualized Sharpe vector zeta of length k.
    
    Layouts:
      - 'gaussian': zeta_i ~ N(0, sigma_zeta^2)
      - 'uniform': zeta_i ~ Uniform[-sqrt(3)*sigma_zeta, sqrt(3)*sigma_zeta]
      - 'bimodal': zeta_i in {-sigma_zeta, +sigma_zeta} with equal probability
    
    Returns annualized zeta vector.
    """
    if layout == 'gaussian':
        return rng.normal(0.0, sigma_zeta, size=k)
    elif layout == 'uniform':
        half = np.sqrt(3) * sigma_zeta
        return rng.uniform(-half, half, size=k)
    elif layout == 'bimodal':
        choices = rng.choice([-sigma_zeta, sigma_zeta], size=k)
        return choices.astype(float)
    else:
        raise ValueError(f'Unknown layout: {layout}')


def generate_fixed_zeta(
    k: int,
    zeta_0: float,
    layout: str,
) -> np.ndarray:
    """Generate deterministic zeta vectors for fixed layouts.
    
    Layouts:
      - 'all_good': zeta = zeta_0 * ones(k)  [annualized]
      - 'one_good': first element = +zeta_0, rest = -zeta_0  [annualized]
      - 'two_good': first two elements = +zeta_0, rest = -zeta_0  [annualized]
    """
    zeta = np.full(k, -zeta_0)
    if layout == 'all_good':
        zeta = np.full(k, zeta_0)
    elif layout == 'one_good':
        zeta[0] = zeta_0
    elif layout == 'two_good':
        zeta[0] = zeta_0
        zeta[1] = zeta_0
    else:
        raise ValueError(f'Unknown fixed layout: {layout}')
    return zeta.astype(float)


def simulate_independent_returns(
    n: int,
    zeta_daily: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate n x k matrix of independent Gaussian daily returns.
    
    r_{t,i} ~ N(zeta_daily[i], 1), independent across t and i.
    
    Returns shape (n, k) array.
    """
    k = len(zeta_daily)
    return rng.normal(loc=zeta_daily, scale=1.0, size=(n, k))


def simulate_correlated_returns(
    n: int,
    zeta_daily: np.ndarray,
    rho: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate n x k matrix of correlated Gaussian daily returns.
    
    Covariance matrix: R = (1-rho)*I + rho*11' (compound-symmetric, unit marginals).
    Uses factor representation for efficiency:
      r_t = zeta_daily + c_t * 1 + e_t
    where c_t ~ N(0, rho), e_t ~ N(0, (1-rho)*I).
    
    Returns shape (n, k) array.
    """
    k = len(zeta_daily)
    # Common factor: shape (n, 1)
    common_factor = rng.normal(0.0, np.sqrt(rho), size=(n, 1))
    # Idiosyncratic: shape (n, k)
    idio = rng.normal(0.0, np.sqrt(1.0 - rho), size=(n, k))
    return zeta_daily + common_factor + idio


def compute_sample_sharpe(returns: np.ndarray) -> np.ndarray:
    """Compute sample Sharpe ratio for each strategy (column).
    
    Sharpe = mean(r) / std(r, ddof=1) for each column.
    
    Returns shape (k,) array.
    """
    means = returns.mean(axis=0)
    stds = returns.std(axis=0, ddof=1)
    # Guard against zero std (degenerate case)
    stds = np.where(stds < 1e-12, 1e-12, stds)
    return means / stds


def sort_and_align(
    hat_zeta: np.ndarray,
    true_zeta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sort observed Sharpe vector ascending and permute true zeta accordingly.
    
    Returns:
      sorted_hat: ascending sorted observed Sharpe vector
      sorted_true: true zeta permuted by same ascending sort
    """
    idx = np.argsort(hat_zeta)
    return hat_zeta[idx], true_zeta[idx]
