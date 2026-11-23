"""Forecasting evaluation, chronological splitting, and residual diagnostics module.

Provides standardized evaluation routines for Phase 4:
1. Strict chronological train/test splitting (strictly avoiding data leakage)
2. Evaluation metrics: MAE, MSE, RMSE, Mean Forecast Error (MFE / Bias)
3. Statistical residual diagnostics (Ljung-Box test, normality, autocorrelation)
"""

import logging
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.stats.diagnostic import acorr_ljungbox

logger = logging.getLogger(__name__)


def chronological_train_test_split(
    series: pd.Series,
    split_date: str = "2023-09-30",
    test_end: Optional[str] = "2024-09-28",
) -> Tuple[pd.Series, pd.Series]:
    """Splits a time series into strictly chronological training and testing sets.

    Guarantees:
    - No random shuffling
    - Temporal order is strictly preserved
    - Test period begins precisely after the training period ends
    """
    clean_series = series.sort_index().dropna()
    split_ts = pd.to_datetime(split_date)

    train = clean_series.loc[:split_ts]
    if test_end:
        test_end_ts = pd.to_datetime(test_end)
        test = clean_series.loc[split_ts + pd.Timedelta(days=1) : test_end_ts]
    else:
        test = clean_series.loc[split_ts + pd.Timedelta(days=1) :]

    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            f"Split produced empty set. Train: {len(train)}, Test: {len(test)}. "
            f"Series range: {clean_series.index.min()} to {clean_series.index.max()}."
        )

    return train, test


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> Dict[str, float]:
    """Calculates forecasting performance metrics: MAE, MSE, RMSE, and Mean Forecast Error (Bias)."""
    # Align on common indices
    common_idx = actual.index.intersection(predicted.index)
    y_true = actual.loc[common_idx].values
    y_pred = predicted.loc[common_idx].values

    if len(y_true) == 0:
        raise ValueError("No overlapping timestamps between actual and predicted series.")

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mfe = float(np.mean(y_true - y_pred))  # Mean Forecast Error (Positive = underforecasting, Negative = overforecasting)

    # Relative MAE against series mean
    mean_actual = float(np.mean(y_true))
    rel_mae = (mae / mean_actual * 100.0) if mean_actual > 0 else 0.0

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mfe_bias": round(mfe, 4),
        "rel_mae_pct": round(rel_mae, 2),
    }


def compute_residual_diagnostics(
    actual: pd.Series,
    predicted: pd.Series,
    lags: int = 10,
) -> Dict[str, Any]:
    """Evaluates statistical properties of forecast residuals e_t = y_t - y_hat_t.

    Checks:
    - Mean residual (bias check)
    - Residual standard deviation
    - Skewness and Kurtosis (normality check)
    - Ljung-Box test for remaining autocorrelation
    """
    common_idx = actual.index.intersection(predicted.index)
    residuals = (actual.loc[common_idx] - predicted.loc[common_idx]).dropna()

    res_mean = float(residuals.mean())
    res_std = float(residuals.std())
    res_skew = float(residuals.skew())
    res_kurt = float(residuals.kurtosis())

    # Ljung-Box test for autocorrelation up to specified lags
    lb_df = acorr_ljungbox(residuals, lags=[lags], return_df=True)
    lb_stat = float(lb_df["lb_stat"].iloc[0])
    lb_pval = float(lb_df["lb_pvalue"].iloc[0])

    is_white_noise = lb_pval >= 0.05

    return {
        "residual_series": residuals,
        "mean": round(res_mean, 4),
        "std": round(res_std, 4),
        "skewness": round(res_skew, 4),
        "kurtosis": round(res_kurt, 4),
        "ljung_box_stat": round(lb_stat, 4),
        "ljung_box_pvalue": round(lb_pval, 6),
        "is_white_noise": is_white_noise,
        "conclusion": "No significant autocorrelation (White Noise)" if is_white_noise else "Residual autocorrelation detected",
    }
