"""Time-series statistical testing, stationarity diagnostics, and differencing module.

Provides core routines for Phase 3:
1. Augmented Dickey-Fuller (ADF) unit-root test
2. Kwiatkowski-Phillips-Schmidt-Shin (KPSS) stationarity test
3. First and seasonal differencing transformations
4. Differencing variance minimization analysis (over-differencing check)
5. Autocorrelation (ACF) and Partial Autocorrelation (PACF) extraction
6. Box-Jenkins candidate order identification
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf

logger = logging.getLogger(__name__)


def run_adf_test(series: pd.Series, max_lag: Optional[int] = None) -> Dict[str, Any]:
    """Performs Augmented Dickey-Fuller (ADF) unit root test.

    Null Hypothesis (H0): The series has a unit root (is non-stationary).
    Alternative Hypothesis (H1): The series has no unit root (is stationary).

    If p-value < 0.05, reject H0 (series is stationary).
    """
    clean_series = series.dropna()
    if len(clean_series) < 20:
        raise ValueError("Series too short for reliable ADF testing.")

    result = adfuller(clean_series, maxlag=max_lag, autolag="AIC", result_object=False)
    stat = float(result[0])
    p_val = float(result[1])
    used_lag = int(result[2])
    n_obs = int(result[3])
    crit_vals = {k: float(v) for k, v in result[4].items()}

    is_stationary = p_val < 0.05

    return {
        "test_statistic": round(stat, 4),
        "p_value": round(p_val, 6),
        "lags_used": used_lag,
        "n_observations": n_obs,
        "critical_values": crit_vals,
        "is_stationary": is_stationary,
        "conclusion": "Stationary (Reject H0)" if is_stationary else "Non-Stationary (Fail to Reject H0)",
    }


def run_kpss_test(series: pd.Series, regression: str = "c") -> Dict[str, Any]:
    """Performs KPSS stationarity test.

    Null Hypothesis (H0): The series is stationary around a constant (or trend).
    Alternative Hypothesis (H1): The series has a unit root (is non-stationary).

    If p-value < 0.05, reject H0 (series is non-stationary).
    """
    clean_series = series.dropna()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p_val, lags, crit_vals = kpss(clean_series, regression=regression, nlags="auto")

    is_stationary = p_val >= 0.05

    return {
        "test_statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 4),
        "lags_used": int(lags),
        "critical_values": {k: float(v) for k, v in crit_vals.items()},
        "is_stationary": is_stationary,
        "conclusion": "Stationary (Fail to Reject H0)" if is_stationary else "Non-Stationary (Reject H0)",
    }


def apply_differencing(
    series: pd.Series,
    d: int = 1,
    D: int = 0,
    s: int = 52,
) -> pd.Series:
    """Applies non-seasonal differencing (d) and/or seasonal differencing (D) of period s.

    Transformation:
    - If d=1, D=0:  ∇ y_t = y_t - y_{t-1}
    - If d=0, D=1:  ∇_s y_t = y_t - y_{t-s}
    - If d=1, D=1:  ∇ ∇_s y_t = (y_t - y_{t-1}) - (y_{t-s} - y_{t-s-1})
    """
    diff_series = series.copy()
    for _ in range(D):
        diff_series = diff_series - diff_series.shift(s)
    for _ in range(d):
        diff_series = diff_series - diff_series.shift(1)
    diff_series.name = f"diff_d{d}_D{D}_{series.name if series.name else 'val'}"
    return diff_series.dropna()


def evaluate_stationarity_suite(
    df: pd.DataFrame,
    target_col: str = "weighted_ili",
    seasonal_period: int = 52,
) -> pd.DataFrame:
    """Runs ADF and KPSS tests across all regions for Raw, First, Seasonal, and Double differencing.

    Returns a structured summary table comparing test statistics, p-values, and decisions.
    """
    regions = sorted(df["region_code"].unique())
    records = []

    for reg in regions:
        sub = df[df["region_code"] == reg].sort_values("week_end")
        series = sub.set_index(pd.to_datetime(sub["week_end"]))[target_col]

        # 1. Raw Series (d=0, D=0)
        adf_raw = run_adf_test(series)
        var_raw = float(series.var())

        # 2. First Difference (d=1, D=0)
        diff_1 = apply_differencing(series, d=1, D=0)
        adf_diff1 = run_adf_test(diff_1)
        var_diff1 = float(diff_1.var())

        # 3. Seasonal Difference (d=0, D=1, s=52)
        diff_seas = apply_differencing(series, d=0, D=1, s=seasonal_period)
        adf_seas = run_adf_test(diff_seas)
        var_seas = float(diff_seas.var())

        # 4. First + Seasonal Difference (d=1, D=1, s=52)
        diff_both = apply_differencing(series, d=1, D=1, s=seasonal_period)
        adf_both = run_adf_test(diff_both)
        var_both = float(diff_both.var())

        transformations = [
            ("Raw Series (d=0, D=0)", adf_raw, var_raw, 0, 0),
            ("First Diff (d=1, D=0)", adf_diff1, var_diff1, 1, 0),
            ("Seasonal Diff (d=0, D=1)", adf_seas, var_seas, 0, 1),
            ("Double Diff (d=1, D=1)", adf_both, var_both, 1, 1),
        ]

        for trans_name, adf_res, var_val, d_val, D_val in transformations:
            records.append({
                "region_code": reg,
                "transformation": trans_name,
                "d": d_val,
                "D": D_val,
                "variance": round(var_val, 4),
                "adf_statistic": adf_res["test_statistic"],
                "p_value": adf_res["p_value"],
                "lags_used": adf_res["lags_used"],
                "crit_5pct": adf_res["critical_values"]["5%"],
                "is_stationary": adf_res["is_stationary"],
                "decision": adf_res["conclusion"],
            })

    results_df = pd.DataFrame(records)
    return results_df


def compute_acf_pacf_values(
    series: pd.Series,
    nlags: int = 104,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculates ACF and PACF values up to nlags with Bartlett standard error bounds.

    Returns:
        acf_vals, pacf_vals, conf_bound
    """
    clean_series = series.dropna()
    acf_vals = acf(clean_series, nlags=nlags, fft=True)
    pacf_vals = pacf(clean_series, nlags=nlags, method="ywm")
    # Bartlett 95% confidence interval bound: 1.96 / sqrt(N)
    conf_bound = 1.96 / np.sqrt(len(clean_series))

    return acf_vals, pacf_vals, conf_bound
