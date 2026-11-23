"""Regional correlation and lead-lag cross-correlation analysis module.

Provides spatial and geographical dynamics routines for Phase 3:
1. Cross-region contemporaneous correlation matrix
2. Cross-Correlation Function (CCF) across leads and lags
3. Lead-lag offset quantification (identifying which regions surge first)
4. Synthesis of transmission pathways and regional synchrony
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_regional_pivot_table(
    df: pd.DataFrame,
    target_col: str = "weighted_ili",
) -> pd.DataFrame:
    """Constructs a wide-format matrix with week_end as index and region codes as columns."""
    df_clean = df.copy()
    df_clean["week_end"] = pd.to_datetime(df_clean["week_end"])
    pivot_df = df_clean.pivot(index="week_end", columns="region_code", values=target_col)
    pivot_df = pivot_df.sort_index()

    # Reorder columns logically: nat first, then hhs1..hhs10
    col_order = ["nat"] + [f"hhs{i}" for i in range(1, 11) if f"hhs{i}" in pivot_df.columns]
    pivot_df = pivot_df[[c for c in col_order if c in pivot_df.columns]]
    return pivot_df


def compute_cross_region_correlation(
    pivot_df: pd.DataFrame,
    method: str = "pearson",
) -> pd.DataFrame:
    """Computes pairwise contemporaneous correlation coefficients across all regions."""
    return pivot_df.corr(method=method)


def compute_lead_lag_ccf(
    series_x: pd.Series,
    series_y: pd.Series,
    max_lag: int = 10,
) -> pd.DataFrame:
    """Computes Cross-Correlation Function (CCF) between series X and Y for lags -max_lag to +max_lag.

    Convention:
    - Positive lag (tau > 0): Correlation between X(t - tau) and Y(t) -> X leads Y.
    - Negative lag (tau < 0): Correlation between X(t + tau) and Y(t) -> X lags Y.
    - Zero lag (tau = 0): Contemporaneous correlation.

    Returns:
        DataFrame with columns: ['lag', 'cross_correlation']
    """
    x = series_x.dropna()
    y = series_y.dropna()

    # Align common timestamps
    common_idx = x.index.intersection(y.index)
    x = x.loc[common_idx]
    y = y.loc[common_idx]

    x_norm = (x - x.mean()) / (x.std(ddof=0))
    y_norm = (y - y.mean()) / (y.std(ddof=0))
    n = len(common_idx)

    lags = list(range(-max_lag, max_lag + 1))
    corrs = []

    for lag in lags:
        if lag > 0:
            # X leads Y: correlate x[0 : n-lag] with y[lag : n]
            corr = float(np.mean(x_norm.iloc[:-lag].values * y_norm.iloc[lag:].values))
        elif lag < 0:
            # X lags Y: correlate x[-lag : n] with y[0 : n+lag]
            abs_lag = abs(lag)
            corr = float(np.mean(x_norm.iloc[abs_lag:].values * y_norm.iloc[:-abs_lag].values))
        else:
            corr = float(np.mean(x_norm.values * y_norm.values))
        corrs.append(corr)

    return pd.DataFrame({"lag": lags, "cross_correlation": corrs})


def analyze_all_lead_lags_vs_benchmark(
    pivot_df: pd.DataFrame,
    benchmark_col: str = "nat",
    max_lag: int = 8,
) -> pd.DataFrame:
    """Evaluates lead-lag offsets for each HHS region relative to the US National benchmark.

    Finds the optimal lag tau* that maximizes cross-correlation:
    - tau* > 0: Region leads US National (surges earlier).
    - tau* = 0: Region is synchronous with US National.
    - tau* < 0: Region lags US National (surges later).
    """
    regions = [col for col in pivot_df.columns if col != benchmark_col]
    records = []

    bench_series = pivot_df[benchmark_col]

    for reg in regions:
        reg_series = pivot_df[reg]
        ccf_df = compute_lead_lag_ccf(reg_series, bench_series, max_lag=max_lag)

        best_row = ccf_df.loc[ccf_df["cross_correlation"].idxmax()]
        opt_lag = int(best_row["lag"])
        max_corr = float(best_row["cross_correlation"])
        lag_zero_corr = float(ccf_df.loc[ccf_df["lag"] == 0, "cross_correlation"].iloc[0])

        if opt_lag > 0:
            timing_role = f"Leads National by {opt_lag} wk(s)"
        elif opt_lag < 0:
            timing_role = f"Lags National by {abs(opt_lag)} wk(s)"
        else:
            timing_role = "Synchronous (0 wk lag)"

        records.append({
            "region_code": reg,
            "optimal_lag": opt_lag,
            "max_cross_correlation": round(max_corr, 4),
            "contemporaneous_corr": round(lag_zero_corr, 4),
            "correlation_gain": round(max_corr - lag_zero_corr, 4),
            "timing_role": timing_role,
        })

    return pd.DataFrame(records).sort_values(by="optimal_lag", ascending=False).reset_index(drop=True)
