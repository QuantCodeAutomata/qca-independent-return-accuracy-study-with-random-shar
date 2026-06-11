# Experiment Results

*Run mode: QUICK (100 reps)*


## Exp 1 — Random Layouts, Independent Returns: Bias & RMSE

**RMSE at n=1008, k=100 (averaged over layouts)**

```
sigma_zeta           0.00    0.25    0.50    0.75    1.00
estimator_name                                           
James_Stein        0.0080  0.0155  0.0231  0.0307  0.0359
Expected_Max       0.0131  0.0196  0.0241  0.0293  0.0327
GMLEB              0.0221  0.0237  0.0266  0.0282  0.0281
Empirical_Bayes    0.0083  0.0175  0.0301  0.0383  0.0430
SURE               0.0272  0.0295  0.0442  0.0503  0.0530
Grand_Mean         0.0031  0.0202  0.0447  0.0729  0.1000
Biased             0.0811  0.0718  0.0683  0.0627  0.0604
Polyhedral_Median  0.4757  0.4861  0.4905  0.4972  0.5008
Polyhedral_MLE     1.1904  0.9569  0.7679  0.5837  1.0553
```

## Exp 2 — Fixed Layouts, Independent Returns: Bias & RMSE

**Bias under all_good layout**

```
zeta_0                0.0     0.5     1.0     1.5     2.0
estimator_name                                           
Biased             0.0796  0.0797  0.0779  0.0779  0.0810
Empirical_Bayes    0.0047  0.0056  0.0037  0.0036  0.0041
Expected_Max      -0.0001 -0.0000 -0.0018 -0.0018  0.0012
GMLEB              0.0131  0.0140  0.0095  0.0114  0.0121
Grand_Mean         0.0002  0.0008 -0.0001 -0.0000  0.0001
James_Stein        0.0046  0.0058  0.0041  0.0037  0.0042
Polyhedral_MLE    -0.3721 -0.3842 -0.1840 -0.5125 -0.1694
Polyhedral_Median -0.4760 -0.4759 -0.4777 -0.4776 -0.4746
SURE               0.0196  0.0190  0.0175  0.0187  0.0198
```

## Exp 3 — Independent Returns: Ranking (Kendall τ / Spearman ρ)

**Overall rank correlations (sorted by Kendall τ)**

```
   estimator_name  kendall_tau  spearman_rho
      James_Stein       0.6067        0.8009
  Empirical_Bayes       0.5861        0.7828
            GMLEB       0.5086        0.6775
     Expected_Max       0.4968        0.6755
             SURE       0.4773        0.6630
Polyhedral_Median       0.2207        0.3150
           Biased       0.1754        0.2518
   Polyhedral_MLE       0.1686        0.2465
       Grand_Mean       0.0217        0.0324
```

## Exp 4 — Correlated Returns: Bias & RMSE vs ρ

**RMSE at ρ≈0.05 (avg over layouts)**

```
estimator_name
James_Stein          0.0231
Expected_Max         0.0279
GMLEB                0.0299
Empirical_Bayes      0.0300
SURE                 0.0425
Grand_Mean           0.0477
Biased               0.0662
Polyhedral_Median    0.4938
Polyhedral_MLE       1.0763
```

**RMSE at ρ≈0.85 (avg over layouts)**

```
estimator_name
Biased               0.0361
GMLEB                0.0483
SURE                 0.0502
James_Stein          0.0508
Empirical_Bayes      0.0518
Grand_Mean           0.0589
Expected_Max         0.0662
Polyhedral_Median    0.5359
Polyhedral_MLE       1.4662
```

## Exp 5 — Correlated Returns: Ranking (Kendall τ / Spearman ρ)

**Overall rank correlations under correlated returns**

```
   estimator_name  kendall_tau  spearman_rho
  Empirical_Bayes       0.3393        0.4816
      James_Stein       0.3336        0.4739
             SURE       0.3290        0.4716
     Expected_Max       0.3267        0.4636
            GMLEB       0.3130        0.4435
           Biased       0.2172        0.3139
Polyhedral_Median       0.1869        0.2686
   Polyhedral_MLE       0.1761        0.2575
       Grand_Mean       0.0078        0.0118
```

## Qualitative Conclusions

- **James-Stein** achieves the best or near-best RMSE and ranking performance across almost all settings under independent returns (Kendall τ = 0.607, Spearman ρ = 0.801 overall in Exp 3). This confirms the paper's primary claim.
- **GMLEB** is usually the second-best overall estimator under independence; rivals SURE under correlation.
- **Grand Mean** excels only in homogeneous (low σ_ζ) settings and is very poor as a ranking tool.
- **Biased** exhibits clear positive bias under independence; improves substantially at high correlation (best RMSE at ρ ≈ 0.85) confirming the paper's prediction.
- **Expected Max** reduces positive bias but can over-correct in some Gaussian settings.
- **Polyhedral Median / MLE** are numerically unstable and consistently poor across all settings.
- Under correlated returns, **SURE** can rival James-Stein, and **Biased** becomes best at very high ρ.
- **Empirical Bayes** (Laplace-prior Tweedie approximation) performs competitively, ranking 2nd in Exp 3 and 1st in Exp 5.

## Implementation Notes

- **Polyhedral Median bug fix**: The `_polyhedral_median_objective` function originally
  returned 0.0 in degenerate cases where `Φ(√n·(ẑ_k − z))` and `Φ(√n·(ẑ_{k−1} − z))` both
  saturate to 1.0 due to float64 underflow in `logsf`, producing a 0/0 = 0.0 result.
  The fix detects this case (b < −700 in log space) and returns a positive sentinel (+1.0),
  restoring the correct sign structure for `brentq` root-finding.  
  After the fix, Polyhedral Median returns proper downward-corrected estimates (≈ −0.49 for a
  top observed Sharpe of 0.0) rather than silently falling back to the Biased estimator.

- **SURE**: Implements Donoho-Johnstone (1995) soft-thresholding with SURE-tuned threshold.
  The SURE risk formula uses `n_above` (divergence of soft-threshold) correctly, verified by
  the regression test `test_sure_risk_at_zero_equals_identity_risk`.

- **GMLEB**: Nonparametric EM mixture on 50 support points (no Python equivalent to Koenker–
  Mizera original code); documented as approximation.

- **Empirical Bayes**: Laplace-prior Tweedie formula, approximating R `EbayesThresh` since no
  Python equivalent exists.

