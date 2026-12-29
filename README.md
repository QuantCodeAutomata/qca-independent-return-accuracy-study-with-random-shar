# Post-Selection Sharpe Ratio Estimators: Monte Carlo Study

Reproducible Monte Carlo framework for evaluating **post-selection estimators** of the true Sharpe ratio of the strategy selected by having the highest in-sample Sharpe ratio among *k* candidates.

Implements and compares nine estimators across independent and correlated-return regimes, random and fixed population-layout designs, and accuracy (bias/RMSE) as well as ranking (Kendall τ / Spearman ρ) criteria.

---

## Repository Structure

```
├── config/
│   └── params.py          # Parameter grids and QUICK_RUN flag
├── data/                  # Placeholder (synthetic data only; no download needed)
├── exp/
│   ├── run_exp1.py        # Exp 1: random layouts, independent returns, bias/RMSE
│   ├── run_exp2.py        # Exp 2: fixed layouts (all-good / one-good / two-good)
│   ├── run_exp3.py        # Exp 3: random layouts, independent returns, ranking
│   ├── run_exp4.py        # Exp 4: random layouts, correlated returns, bias/RMSE
│   └── run_exp5.py        # Exp 5: random layouts, correlated returns, ranking
├── results/
│   ├── RESULTS.md         # Summary of all experiment findings
│   └── *.png / *.csv / *.parquet   # Output artefacts
├── src/
│   ├── aggregation.py     # bias/RMSE, regret, rank-correlation utilities
│   ├── estimators.py      # All 9 post-selection estimators
│   ├── plotting.py        # Plotting helpers (matplotlib / seaborn)
│   └── simulation.py      # Data generation: zeta layouts + return matrices
├── tests/
│   ├── test_aggregation.py
│   ├── test_estimators.py
│   └── test_simulation.py
├── run_all.py             # Master script that runs all five experiments
├── requirements.txt
└── README.md
```

---

## Estimators Implemented

| Name | Description |
|------|-------------|
| **Biased** | Raw maximum observed Sharpe (naïve, selection-biased) |
| **Grand Mean** | Mean of all *k* observed Sharpes (no selection correction) |
| **James-Stein** | Shrinkage toward the grand mean; `s_v = max(0, 1-(k-2)/n / ‖ĥ-z̄‖²)` |
| **Expected Max** | Subtract order-statistic correction `c(k,n)` from the max |
| **Polyhedral Median** | Numerical root of truncated-normal median equation |
| **Polyhedral MLE** | Maximize truncated-normal log-likelihood |
| **SURE** | Donoho–Johnstone soft-threshold with SURE-optimal tuning |
| **GMLEB** | Nonparametric EM posterior mean (Greenshtein–Meir Local EB) |
| **Empirical Bayes** | Laplace-prior EB via Tweedie formula (approximates EbayesThresh) |

---

## Experiments

| ID | Description | Key parameters |
|----|-------------|----------------|
| **Exp 1** | Accuracy under random population layouts (Gaussian, Uniform, Bimodal), independent returns | k ∈ {10,100,1000}; n ∈ {504,1008,2016}; σ_ζ ∈ {0,0.25,0.5,0.75,1.0}; 500 reps |
| **Exp 2** | Accuracy under fixed layouts (all-good, one-good, two-good), independent returns | k=100; n=1008; ζ₀ ∈ {0,0.5,1.0,1.5,2.0}; 500 reps |
| **Exp 3** | Cross-episode ranking (Kendall τ, Spearman ρ) under independent returns | 500 random corners; n ∈ {126,252,504,1008,2016}; 8 reps per setting |
| **Exp 4** | Accuracy under compound-symmetric correlated returns | ρ grid 0.05–0.95; k=100; n=1008; 500 reps |
| **Exp 5** | Cross-episode ranking under correlated returns | 800 random corners with ρ ~ U[0,0.9] |

---

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run all experiments (reduced replications for fast testing)

```bash
QUICK_RUN=1 python run_all.py
```

### Run full experiments (500 / 8-rep settings — may take ~45 min)

```bash
python run_all.py
```

### Run tests

```bash
pytest tests/ -v
```

---

## Key Findings (see `results/RESULTS.md` for full tables)

* **James-Stein** achieves the lowest or near-lowest RMSE across almost all settings under
  independent returns and is the best overall ranking estimator.
* **GMLEB** is usually second-best in accuracy and ranking under independent returns.
* **Grand Mean** performs well only in homogeneous (low σ_ζ) settings.
* **Biased** shows strong upward bias under independence but improves substantially at high
  cross-strategy correlation ρ, where it can become the best method.
* **Polyhedral Median / MLE** are numerically unstable and consistently poor.

---

## Data

All experiments use **synthetic Gaussian daily returns** generated from NumPy. No external
data download is required. The `data/` directory is kept as a placeholder to satisfy the
repository convention.

---

## Reproducibility

* Random seeds are fixed per experiment via `numpy.random.default_rng`.
* Corner tables for Exp 3 and Exp 5 are saved to `results/exp3_corners.csv` and
  `results/exp5_corners.csv` for verification.
* Set `QUICK_RUN=1` for fast (≈10 min) runs with 100 replications; omit for full 500-rep runs.

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/019eb5c4-8b25-72a0-ada0-bb587045ab82--post-selection-estimation-of-sharpe-ratios-pav)) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
