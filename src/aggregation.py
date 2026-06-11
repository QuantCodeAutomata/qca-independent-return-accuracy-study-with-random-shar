import numpy as np
import pandas as pd
from scipy import stats
from typing import List

ESTIMATOR_NAMES = [
    'Biased', 'Grand_Mean', 'James_Stein', 'Expected_Max',
    'Polyhedral_Median', 'Polyhedral_MLE', 'SURE', 'GMLEB', 'Empirical_Bayes'
]


def compute_bias_rmse(
    df: pd.DataFrame,
    group_cols: List[str],
) -> pd.DataFrame:
    """Compute bias and RMSE for each estimator grouped by group_cols.
    
    Args:
        df: long-format DataFrame with columns [*group_cols, 'truth_selected', 'estimator_name', 'estimate']
        group_cols: columns to group by
    
    Returns:
        DataFrame with columns [*group_cols, 'estimator_name', 'bias', 'rmse']
    """
    df = df.copy()
    df['error'] = df['estimate'] - df['truth_selected']
    df['sq_error'] = df['error'] ** 2
    
    agg = df.groupby(group_cols + ['estimator_name']).agg(
        bias=('error', 'mean'),
        rmse=('sq_error', lambda x: np.sqrt(x.mean())),
        count=('error', 'count')
    ).reset_index()
    return agg


def compute_regret(
    bias_rmse_df: pd.DataFrame,
    group_cols: List[str],
) -> pd.DataFrame:
    """Compute regret = RMSE_m / min_j RMSE_j for each parameter setting.
    
    Args:
        bias_rmse_df: output of compute_bias_rmse
        group_cols: columns defining parameter settings (excluding 'estimator_name')
    
    Returns:
        DataFrame with added 'regret' column
    """
    df = bias_rmse_df.copy()
    # For each group setting, compute min RMSE across estimators
    min_rmse = df.groupby(group_cols)['rmse'].min().reset_index()
    min_rmse.rename(columns={'rmse': 'min_rmse'}, inplace=True)
    df = df.merge(min_rmse, on=group_cols)
    df['regret'] = df['rmse'] / df['min_rmse'].clip(lower=1e-12)
    return df


def compute_rank_correlations(
    df: pd.DataFrame,
    group_cols: List[str],
) -> pd.DataFrame:
    """Compute Kendall's tau and Spearman's rho between each estimator's outputs
    and the true selected Sharpe ratios, grouped by group_cols.
    
    Args:
        df: wide-format DataFrame with columns [*group_cols, 'truth_selected',
            *estimator_columns]
        group_cols: columns to group by
    
    Returns:
        DataFrame with columns [*group_cols, 'estimator_name', 'kendall_tau', 'spearman_rho']
    """
    results = []
    estimator_cols = [c for c in df.columns if c in ESTIMATOR_NAMES]
    
    for group_vals, group_df in df.groupby(group_cols):
        if not isinstance(group_vals, tuple):
            group_vals = (group_vals,)
        truth = group_df['truth_selected'].values
        if len(truth) < 5:
            continue
        for est in estimator_cols:
            estimates = group_df[est].values
            tau, _ = stats.kendalltau(estimates, truth)
            rho, _ = stats.spearmanr(estimates, truth)
            row = dict(zip(group_cols, group_vals))
            row['estimator_name'] = est
            row['kendall_tau'] = tau
            row['spearman_rho'] = rho
            results.append(row)
    
    return pd.DataFrame(results)


def long_to_wide(
    long_df: pd.DataFrame,
    id_cols: List[str],
) -> pd.DataFrame:
    """Convert long-format results to wide-format with one column per estimator."""
    return long_df.pivot_table(
        index=id_cols,
        columns='estimator_name',
        values='estimate',
        aggfunc='first'
    ).reset_index()
