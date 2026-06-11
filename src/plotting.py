import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional

ESTIMATOR_COLORS = {
    'Biased': '#e41a1c',
    'Grand_Mean': '#377eb8',
    'James_Stein': '#4daf4a',
    'GMLEB': '#984ea3',
    'SURE': '#ff7f00',
    'Expected_Max': '#a65628',
    'Empirical_Bayes': '#f781bf',
    'Polyhedral_Median': '#999999',
    'Polyhedral_MLE': '#66c2a5',
}

MAIN_ESTIMATORS = [
    'Biased', 'Grand_Mean', 'James_Stein', 'GMLEB', 'SURE',
    'Expected_Max', 'Empirical_Bayes'
]


def plot_bias_rmse_vs_sigma(
    data: pd.DataFrame,
    metric: str,
    facet_row: str,
    facet_col: str,
    x_col: str,
    estimators: List[str],
    title: str,
    save_path: str,
    figsize: tuple = (14, 10),
):
    """Plot bias or RMSE vs sigma_zeta faceted by layout and k (or n)."""
    rows = sorted(data[facet_row].unique())
    cols = sorted(data[facet_col].unique())
    
    fig, axes = plt.subplots(len(rows), len(cols), figsize=figsize, sharex=False, sharey=False)
    if len(rows) == 1:
        axes = axes[None, :]
    if len(cols) == 1:
        axes = axes[:, None]
    
    for i, row_val in enumerate(rows):
        for j, col_val in enumerate(cols):
            ax = axes[i, j]
            subset = data[(data[facet_row] == row_val) & (data[facet_col] == col_val)]
            for est in estimators:
                est_data = subset[subset['estimator_name'] == est]
                if est_data.empty:
                    continue
                ax.plot(
                    est_data[x_col], est_data[metric],
                    label=est, color=ESTIMATOR_COLORS.get(est, 'black'),
                    linewidth=1.5, marker='o', markersize=3
                )
            ax.axhline(0, color='black', linestyle='--', linewidth=0.7, alpha=0.5)
            ax.set_title(f'{facet_row}={row_val}, {facet_col}={col_val}', fontsize=8)
            ax.set_xlabel(x_col, fontsize=7)
            ax.set_ylabel(metric, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
    
    # Legend outside
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=12)
    plt.tight_layout(rect=[0, 0.06, 1, 0.97])
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_regret_cdf(
    regret_df: pd.DataFrame,
    facet_col: str,
    estimators: List[str],
    title: str,
    save_path: str,
    figsize: tuple = (14, 4),
):
    """Plot performance-profile regret CDFs faceted by layout."""
    facet_vals = sorted(regret_df[facet_col].unique())
    fig, axes = plt.subplots(1, len(facet_vals), figsize=figsize, sharey=True)
    if len(facet_vals) == 1:
        axes = [axes]
    
    for ax, fval in zip(axes, facet_vals):
        subset = regret_df[regret_df[facet_col] == fval]
        for est in estimators:
            est_data = subset[subset['estimator_name'] == est]['regret'].values
            if len(est_data) == 0:
                continue
            sorted_r = np.sort(est_data)
            cdf = np.arange(1, len(sorted_r) + 1) / len(sorted_r)
            ax.step(sorted_r, cdf, label=est,
                    color=ESTIMATOR_COLORS.get(est, 'black'), linewidth=1.5)
        ax.set_title(f'{facet_col}={fval}', fontsize=9)
        ax.set_xlabel('Regret (RMSE / min RMSE)', fontsize=8)
        ax.set_ylabel('CDF', fontsize=8)
        ax.set_xlim(left=1.0)
        ax.grid(True, alpha=0.3)
    
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(title, fontsize=11)
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_rank_correlation_table(
    rank_df: pd.DataFrame,
    metric: str,
    title: str,
    save_path: str,
    figsize: tuple = (10, 6),
):
    """Plot rank correlation table as a heatmap."""
    pivot = rank_df.pivot_table(index='estimator_name', values=metric, aggfunc='mean')
    pivot = pivot.sort_values(metric, ascending=False)
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax,
                vmin=-0.1, vmax=0.8, linewidths=0.5)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel('')
    ax.set_ylabel('Estimator')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
