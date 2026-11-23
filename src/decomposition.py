"""Statistical summary, seasonal analysis, and time-series decomposition module.

Provides analytical routines for Phase 2:
1. Descriptive statistical profiling across surveillance metrics
2. Regular weekly time-series extraction with MMWR Saturday frequency
3. Season-by-season peak magnitude, timing, and severity classification
4. Seasonal and Trend decomposition using Loess (STL)
5. Relative variance decomposition across trend, seasonal, and residual components
"""

import logging
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL, DecomposeResult

logger = logging.getLogger(__name__)


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Computes comprehensive descriptive statistics across core surveillance metrics."""
    metrics = [
        "weighted_ili",
        "unweighted_ili",
        "num_ili",
        "total_patients",
        "num_providers",
    ]
    records = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        series = df[metric].dropna()
        q25 = series.quantile(0.25)
        q75 = series.quantile(0.75)
        iqr = q75 - q25
        records.append({
            "metric": metric,
            "count": int(series.count()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "median": float(series.median()),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(iqr),
            "min": float(series.min()),
            "max": float(series.max()),
            "skewness": float(series.skew()),
            "kurtosis": float(series.kurtosis()),
        })
    stats_df = pd.DataFrame(records).set_index("metric")
    return stats_df


def extract_region_series(
    df: pd.DataFrame,
    region_code: str = "nat",
    target_col: str = "weighted_ili",
) -> pd.Series:
    """Extracts a strictly ordered, regularly indexed weekly time series for a region.

    Uses `week_end` (MMWR Saturday) as the index with frequency `W-SAT`.
    """
    sub = df[df["region_code"] == region_code].copy()
    if sub.empty:
        raise ValueError(f"No records found for region_code '{region_code}'.")

    sub["week_end"] = pd.to_datetime(sub["week_end"])
    sub = sub.sort_values("week_end").drop_duplicates(subset=["week_end"])
    series = sub.set_index("week_end")[target_col].asfreq("W-SAT")
    series.name = f"{region_code}_{target_col}"
    return series


def compute_season_peak_metrics(
    df: pd.DataFrame,
    region_code: str = "nat",
    target_col: str = "weighted_ili",
) -> pd.DataFrame:
    """Analyzes each surveillance season: peak % ILI, peak MMWR week, peak date, and severity.

    Severity Classification:
    - Anomaly / Pandemically Suppressed: 2020-2021 (Peak < 2.0%)
    - Mild: Peak < 3.5%
    - Moderate: 3.5% <= Peak < 6.0%
    - Severe / High: Peak >= 6.0%
    """
    sub = df[df["region_code"] == region_code].copy()
    sub["week_end"] = pd.to_datetime(sub["week_end"])

    rows = []
    for season, group in sub.groupby("season"):
        total_weeks = len(group)
        peak_idx = group[target_col].idxmax()
        peak_row = group.loc[peak_idx]
        peak_val = float(peak_row[target_col])
        peak_week = int(peak_row["week"])
        peak_year = int(peak_row["year"])
        peak_date = str(peak_row["week_end"].date())
        avg_ili = float(group[target_col].mean())

        # Determine severity category
        if season == "2020-2021" or group["is_covid_anomaly"].all():
            severity = "Pandemic Anomaly (Suppressed)"
        elif peak_val >= 6.0:
            severity = "Severe / High"
        elif peak_val >= 3.5:
            severity = "Moderate"
        else:
            severity = "Mild"

        rows.append({
            "season": season,
            "region_code": region_code,
            "weeks_recorded": total_weeks,
            "peak_weighted_ili": round(peak_val, 3),
            "peak_mmwr_week": peak_week,
            "peak_year": peak_year,
            "peak_date": peak_date,
            "mean_weighted_ili": round(avg_ili, 3),
            "severity_category": severity,
        })

    peaks_df = pd.DataFrame(rows).sort_values("season").reset_index(drop=True)
    return peaks_df


def perform_stl_decomposition(
    series: pd.Series,
    period: int = 52,
    seasonal: int = 13,
    robust: bool = True,
) -> DecomposeResult:
    """Executes Seasonal and Trend decomposition using Loess (STL).

    Args:
        series: Regularly indexed time series (frequency W-SAT).
        period: Annual cycle period in weeks (52 for weekly surveillance data).
        seasonal: Loess window length for seasonal component (must be odd, default 13).
        robust: Uses robust iteratively reweighted least squares to prevent outliers
                (e.g., COVID shock or extreme winter peaks) from distorting the trend.

    Returns:
        statsmodels DecomposeResult containing: observed, trend, seasonal, resid.
    """
    stl = STL(series, period=period, seasonal=seasonal, robust=robust)
    result = stl.fit()
    return result


def calculate_variance_explained(decomp: DecomposeResult) -> Dict[str, float]:
    """Calculates relative variance contribution of Trend, Seasonality, and Residuals.

    Following Cleveland et al. (1990):
    Var(Observed) ~= Var(Trend) + Var(Seasonal) + Var(Residual) + cross-terms.
    Returns percentage of total variance explained by each component.
    """
    var_obs = float(np.var(decomp.observed))
    var_trend = float(np.var(decomp.trend))
    var_seas = float(np.var(decomp.seasonal))
    var_resid = float(np.var(decomp.resid))

    sum_var = var_trend + var_seas + var_resid
    return {
        "var_observed": round(var_obs, 4),
        "pct_trend": round((var_trend / sum_var) * 100.0, 2),
        "pct_seasonal": round((var_seas / sum_var) * 100.0, 2),
        "pct_residual": round((var_resid / sum_var) * 100.0, 2),
    }
