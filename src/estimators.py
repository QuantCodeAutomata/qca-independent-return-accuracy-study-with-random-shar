import numpy as np
from scipy import stats, optimize
from typing import Tuple, Optional


def estimator_biased(hat_zeta: np.ndarray, n: int) -> float:
    """Biased estimator: return the maximum observed Sharpe ratio (hat_zeta_k)."""
    return float(hat_zeta[-1])


def estimator_grand_mean(hat_zeta: np.ndarray, n: int) -> float:
    """Grand Mean estimator: return the mean of all observed Sharpe ratios."""
    return float(np.mean(hat_zeta))


def estimator_james_stein(hat_zeta: np.ndarray, n: int) -> float:
    """James-Stein estimator shrinking the top Sharpe toward the grand mean.
    
    Let zbar = mean(hat_zeta), compute:
      s_v = max(0, 1 - ((k-2)/n) / ||hat_zeta - zbar||^2)
    Estimate: zbar + s_v * (hat_zeta_k - zbar)
    """
    k = len(hat_zeta)
    if k < 3:
        return float(hat_zeta[-1])
    zbar = np.mean(hat_zeta)
    centered = hat_zeta - zbar
    sq_norm = np.dot(centered, centered)
    TOL = 1e-15
    if sq_norm < TOL:
        return float(zbar)
    shrinkage = 1.0 - ((k - 2) / n) / sq_norm
    s_v = max(0.0, shrinkage)
    return float(zbar + s_v * (hat_zeta[-1] - zbar))


def estimator_expected_max(hat_zeta: np.ndarray, n: int) -> float:
    """Expected Max estimator: correct for winner's curse using order-statistic expectation.
    
    c(k, n) = n^{-1/2} * [(1-gamma)*Phi^{-1}(1-1/k) + gamma*Phi^{-1}(1-1/(k*e))]
    where gamma = 0.5772157 (Euler-Mascheroni constant).
    
    Estimate: hat_zeta_k - c(k, n)
    """
    k = len(hat_zeta)
    gamma_em = 0.5772157
    e = np.e
    # Guard against k=1
    if k == 1:
        return float(hat_zeta[-1])
    # Phi^{-1}(1 - 1/k)
    q1 = stats.norm.ppf(1.0 - 1.0 / k)
    # Phi^{-1}(1 - 1/(k*e))
    val2 = 1.0 - 1.0 / (k * e)
    val2 = np.clip(val2, 1e-15, 1.0 - 1e-15)
    q2 = stats.norm.ppf(val2)
    c_kn = (1.0 / np.sqrt(n)) * ((1.0 - gamma_em) * q1 + gamma_em * q2)
    return float(hat_zeta[-1] - c_kn)


def _polyhedral_median_objective(
    z: float,
    hat_top: float,
    hat_second: float,
    n: int,
) -> float:
    """Objective for Polyhedral Median: equation to zero.

    Find z so that hat_top is the median of Tr-N(z, 1/n; hat_second, +inf):

        [Phi(sqrt(n)*(hat_top - z)) - Phi(sqrt(n)*(hat_second - z))]
        / [1 - Phi(sqrt(n)*(hat_second - z))]  =  1/2

    Rearranged: f(z) = LHS - 0.5 * [1 - Phi(b)]  =  0  (where LHS = Phi(a)-Phi(b)).

    When z << hat_second both Phi(a) and Phi(b) saturate to 1.0 in float64
    (b = sqrt(n)*(hat_second - z) >> 8.3), giving 0/0 = 0 numerically.
    Theoretically f(z) → +∞ in this regime, so we detect saturation and
    return a positive sentinel.
    """
    sn = np.sqrt(n)
    a = sn * (hat_top - z)
    b = sn * (hat_second - z)

    # Use log-CDF to detect saturation (logsf = log(1 - Phi))
    log_sf_b = stats.norm.logsf(b)   # log(1 - Phi(b))
    if log_sf_b < -700:
        # 1 - Phi(b) is numerically zero → f is theoretically > 0 → return +1
        return 1.0

    phi_a = stats.norm.cdf(a)
    phi_b = stats.norm.cdf(b)
    lhs = phi_a - phi_b
    rhs = 0.5 * (1.0 - phi_b)
    return float(lhs - rhs)


def estimator_polyhedral_median(
    hat_zeta: np.ndarray,
    n: int,
    bracket_half: float = 15.0,
) -> float:
    """Polyhedral Median estimator via numerical root finding.
    
    Solves for z: 1/2 = [Phi(sqrt(n)*(hat_k - z)) - Phi(sqrt(n)*(hat_{k-1} - z))]
                         / [1 - Phi(sqrt(n)*(hat_{k-1} - z))]
    """
    hat_top = hat_zeta[-1]
    if len(hat_zeta) < 2:
        return float(hat_top)
    hat_second = hat_zeta[-2]
    
    lo = hat_top - bracket_half
    hi = hat_top + bracket_half
    
    try:
        f_lo = _polyhedral_median_objective(lo, hat_top, hat_second, n)
        f_hi = _polyhedral_median_objective(hi, hat_top, hat_second, n)
        # Expand bracket if needed
        for _ in range(20):
            if f_lo * f_hi < 0:
                break
            bracket_half *= 2.0
            lo = hat_top - bracket_half
            hi = hat_top + bracket_half
            f_lo = _polyhedral_median_objective(lo, hat_top, hat_second, n)
            f_hi = _polyhedral_median_objective(hi, hat_top, hat_second, n)
        
        if f_lo * f_hi >= 0:
            # No sign change found; fall back to biased
            return float(hat_top)
        
        root = optimize.brentq(
            _polyhedral_median_objective,
            lo, hi,
            args=(hat_top, hat_second, n),
            xtol=1e-8, maxiter=200,
        )
        return float(root)
    except Exception:
        return float(hat_top)


def _polyhedral_mle_loglik(
    z: float,
    hat_top: float,
    hat_second: float,
    n: int,
) -> float:
    """Truncated-normal log-likelihood for Polyhedral MLE.
    
    Observed x = sqrt(n) * hat_top, truncation threshold = sqrt(n) * hat_second.
    Model: x | z ~ N(sqrt(n)*z, 1) truncated to x > sqrt(n)*hat_second.
    
    Log-likelihood: logpdf(x; mu) - logsf(threshold; mu)
    where mu = sqrt(n) * z.
    """
    sn = np.sqrt(n)
    x = sn * hat_top
    threshold = sn * hat_second
    mu = sn * z
    # Use logpdf and logsf for numerical stability
    ll = stats.norm.logpdf(x, loc=mu, scale=1.0) - stats.norm.logsf(threshold, loc=mu, scale=1.0)
    return float(ll)


def estimator_polyhedral_mle(
    hat_zeta: np.ndarray,
    n: int,
) -> float:
    """Polyhedral MLE estimator: maximize truncated normal likelihood.
    
    Maximize log-likelihood over z in [hat_second - 10, hat_top + 5].
    """
    hat_top = hat_zeta[-1]
    if len(hat_zeta) < 2:
        return float(hat_top)
    hat_second = hat_zeta[-2]
    
    lo = hat_second - 10.0
    hi = hat_top + 5.0
    
    try:
        result = optimize.minimize_scalar(
            lambda z: -_polyhedral_mle_loglik(z, hat_top, hat_second, n),
            bounds=(lo, hi),
            method='bounded',
        )
        return float(result.x)
    except Exception:
        return float(hat_top)


def _sure_soft_threshold(
    x: np.ndarray,
    t: float,
    sigma: float,
) -> np.ndarray:
    """Apply soft-thresholding: sign(x) * max(|x| - t, 0)."""
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def _sure_risk(
    x: np.ndarray,
    t: float,
    sigma: float,
) -> float:
    """Stein's Unbiased Risk Estimate for soft-thresholding.

    Derived via Stein's identity: SURE = ||delta_t(x)-x||^2 - k*sigma^2 + 2*sigma^2*div(delta_t)

    Since ||delta_t(x)-x||^2 = sum_i min(x_i^2, t^2)
    and   div(delta_t)       = #{|x_i| > t}  (slope is 1 above threshold, 0 below),

        SURE(t) = sum_i min(x_i^2, t^2) - k*sigma^2 + 2*sigma^2 * n_above

    Verification: at t=0, n_above=k, sum min(.,0)=0  →  SURE(0) = k*sigma^2 = identity risk. ✓
    Custom — Context7 found no library equivalent (Donoho-Johnstone 1995 Eq.)
    """
    abs_x = np.abs(x)
    # n_above: number of |x_i| strictly above the threshold (divergence of delta_t)
    n_above = int(np.sum(abs_x > t))
    risk = np.sum(np.minimum(abs_x**2, t**2)) - len(x) * sigma**2 + 2.0 * sigma**2 * n_above
    return float(risk)


def estimator_sure(
    hat_zeta: np.ndarray,
    n: int,
) -> float:
    """SURE estimator: Donoho-Johnstone soft-threshold with SURE-optimal threshold.
    
    Center the full observed Sharpe vector by subtracting the grand mean.
    Apply SURE-based soft thresholding in centered normal-means form.
    Noise std = 1/sqrt(n) (since sample Sharpe has approx std 1/sqrt(n)).
    Extract the selected element's estimate and add back the grand mean.
    """
    k = len(hat_zeta)
    if k < 3:
        return float(hat_zeta[-1])
    
    zbar = np.mean(hat_zeta)
    centered = hat_zeta - zbar
    sigma = 1.0 / np.sqrt(n)
    
    # Grid of candidate thresholds based on absolute centered observations
    abs_vals = np.sort(np.abs(centered))
    # Also include 0 and values up to max
    candidate_t = np.concatenate([[0.0], abs_vals, np.linspace(0, abs_vals[-1] * 1.5, 50)])
    candidate_t = np.unique(candidate_t)
    
    best_t = 0.0
    best_risk = np.inf
    for t in candidate_t:
        risk = _sure_risk(centered, t, sigma)
        if risk < best_risk:
            best_risk = risk
            best_t = t
    
    # Apply soft-thresholding to the centered vector
    centered_est = _sure_soft_threshold(centered, best_t, sigma)
    # Return estimate for selected element (last in sorted order)
    return float(centered_est[-1] + zbar)


def _gmleb_posterior_mean(
    hat_zeta: np.ndarray,
    n: int,
) -> np.ndarray:
    """GMLEB: Greenshtein-Meir Local Empirical Bayes posterior mean estimation.
    
    Approximate the prior G by a nonparametric mixture of Gaussians fitted via EM.
    Each observation x_i ~ N(mu_i, sigma^2) where sigma = 1/sqrt(n).
    Fit a discrete mixture: G = sum_j pi_j * delta(mu_j)
    using a grid of support points, then compute posterior means.
    
    Custom -- Context7 found no direct Python GMLEB equivalent.
    """
    sigma = 1.0 / np.sqrt(n)  # noise std
    k = len(hat_zeta)
    
    # Use 50 support points spanning the range of observations
    obs_min = hat_zeta.min()
    obs_max = hat_zeta.max()
    span = max(obs_max - obs_min, 4.0 * sigma)
    support = np.linspace(obs_min - span * 0.5, obs_max + span * 0.5, 50)
    m = len(support)
    
    # EM to fit mixture weights
    # Likelihood matrix: L[i, j] = phi(x_i; support_j, sigma)
    L = stats.norm.pdf(
        hat_zeta[:, None], loc=support[None, :], scale=sigma
    )  # (k, m)
    
    # Initialize weights uniformly
    pi = np.ones(m) / m
    
    for _ in range(200):
        # E-step: responsibilities
        num = L * pi[None, :]
        denom = num.sum(axis=1, keepdims=True)
        denom = np.where(denom < 1e-300, 1e-300, denom)
        r = num / denom  # (k, m)
        # M-step: update weights
        pi_new = r.mean(axis=0)
        pi_new = np.where(pi_new < 1e-12, 0.0, pi_new)
        pi_new /= pi_new.sum()
        if np.max(np.abs(pi_new - pi)) < 1e-8:
            pi = pi_new
            break
        pi = pi_new
    
    # Posterior mean for each observation
    num = L * pi[None, :]
    denom = num.sum(axis=1)
    denom = np.where(denom < 1e-300, 1e-300, denom)
    post_mean = (num * support[None, :]).sum(axis=1) / denom  # (k,)
    return post_mean


def estimator_gmleb(
    hat_zeta: np.ndarray,
    n: int,
) -> float:
    """GMLEB estimator for the selected strategy's Sharpe ratio.
    
    Center by grand mean, apply nonparametric EM posterior mean,
    extract selected element, add grand mean back.
    """
    k = len(hat_zeta)
    if k < 3:
        return float(hat_zeta[-1])
    zbar = np.mean(hat_zeta)
    centered = hat_zeta - zbar
    post_means = _gmleb_posterior_mean(centered, n)
    return float(post_means[-1] + zbar)


def _laplace_normal_log_marginal(
    x: np.ndarray,
    a: float,
    sigma: float,
) -> np.ndarray:
    """Numerically stable log-marginal density under Laplace(0, a) prior.
    
    p(x) = (1/(2a)) * exp(sigma^2/(2a^2)) *
           [exp(x/a)*Phi(-x/sigma - sigma/a) + exp(-x/a)*Phi(x/sigma - sigma/a)]
    
    Uses logcdf for numerical stability.
    """
    s2 = sigma ** 2
    v = sigma / a  # sigma/a ratio
    abs_x = np.abs(x)
    # log_t1 = log[(1/(2a)) * exp(sigma^2/(2a^2))] + abs_x/a + logcdf(-abs_x/sigma - v)
    # log_t2 = log[(1/(2a)) * exp(sigma^2/(2a^2))] - abs_x/a + logcdf(abs_x/sigma - v)
    log_const = -np.log(2.0 * a) + s2 / (2.0 * a ** 2)
    log_t1 = log_const + abs_x / a + stats.norm.logcdf(-abs_x / sigma - v)
    log_t2 = log_const - abs_x / a + stats.norm.logcdf(abs_x / sigma - v)
    return np.logaddexp(log_t1, log_t2)


def _eb_estimate_scale(x: np.ndarray, sigma: float) -> float:
    """Estimate Laplace prior scale 'a' by maximum marginal likelihood.
    
    Custom -- approximates R EbayesThresh since no Python equivalent exists.
    Searches log(a) in [-8, 4] (a in [0.0003, 55]).
    """
    def neg_log_marg(log_a: float) -> float:
        a = np.exp(log_a)
        log_p = _laplace_normal_log_marginal(x, a, sigma)
        # Replace -inf with large finite penalty
        log_p = np.where(np.isfinite(log_p), log_p, -1e20)
        return float(-np.sum(log_p))

    try:
        result = optimize.minimize_scalar(
            neg_log_marg,
            bounds=(-8.0, 4.0),
            method='bounded',
        )
        return float(np.exp(result.x))
    except Exception:
        return float(np.std(x) + 1e-8)


def estimator_empirical_bayes(
    hat_zeta: np.ndarray,
    n: int,
) -> float:
    """Empirical Bayes estimator (EbayesThresh approximation).
    
    Fits a Laplace prior via marginal likelihood maximization, then computes
    the posterior mean for the selected element using the Tweedie formula.
    Centers by grand mean before applying EB; adds it back at the end.
    
    Custom -- approximates R EbayesThresh since no Python equivalent exists.
    Reference: Johnstone & Silverman (2004, 2005) EbayesThresh.
    """
    k = len(hat_zeta)
    if k < 3:
        return float(hat_zeta[-1])

    zbar = np.mean(hat_zeta)
    x = hat_zeta - zbar            # centered observations
    sigma = 1.0 / np.sqrt(n)       # noise std per observation
    s2 = sigma ** 2

    # Step 1: estimate Laplace scale
    a = _eb_estimate_scale(x, sigma)
    a = max(a, 1e-6)               # guard against degenerate scale

    # Step 2: posterior mean via Tweedie formula E[mu|x] = x + sigma^2 * score(x)
    # score(x) = d/dx log p(x)
    # For the symmetric Laplace marginal, using logcdf-based computation:
    #   score(x) = (1/a) * tanh-like term
    # Exact expression via log-domain differences for the selected element only:
    v = sigma / a
    xi = x[-1]                     # selected element's centered observation
    abs_xi = abs(xi)
    log_t1 = abs_xi / a + stats.norm.logcdf(-abs_xi / sigma - v)
    log_t2 = -abs_xi / a + stats.norm.logcdf(abs_xi / sigma - v)

    # score = (1/a) * sign(xi) * (exp(log_t1) - exp(log_t2)) / (exp(log_t1) + exp(log_t2))
    # Using log-sum-exp for stability:
    log_max = max(log_t1, log_t2)
    t1_r = np.exp(log_t1 - log_max)
    t2_r = np.exp(log_t2 - log_max)
    denom = t1_r + t2_r
    if denom < 1e-300:
        score = 0.0
    else:
        score = (np.sign(xi) / a) * (t1_r - t2_r) / denom

    post_mean_selected = xi + s2 * score
    return float(post_mean_selected + zbar)


def compute_all_estimators(
    hat_zeta_sorted: np.ndarray,
    n: int,
) -> dict:
    """Compute all 9 post-selection estimators for the selected strategy.
    
    Args:
        hat_zeta_sorted: ascending-sorted observed Sharpe vector (length k)
        n: number of time periods
    
    Returns:
        dict mapping estimator name to float estimate
    """
    return {
        'Biased': estimator_biased(hat_zeta_sorted, n),
        'Grand_Mean': estimator_grand_mean(hat_zeta_sorted, n),
        'James_Stein': estimator_james_stein(hat_zeta_sorted, n),
        'Expected_Max': estimator_expected_max(hat_zeta_sorted, n),
        'Polyhedral_Median': estimator_polyhedral_median(hat_zeta_sorted, n),
        'Polyhedral_MLE': estimator_polyhedral_mle(hat_zeta_sorted, n),
        'SURE': estimator_sure(hat_zeta_sorted, n),
        'GMLEB': estimator_gmleb(hat_zeta_sorted, n),
        'Empirical_Bayes': estimator_empirical_bayes(hat_zeta_sorted, n),
    }
