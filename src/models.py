"""Statistical and machine-learning time-series forecasting models module for FluCast.

Implements forecasting models:
1. Baseline: Naive and Seasonal Naive (s=52)
2. Triple Exponential Smoothing (Holt-Winters with damped trend and annual seasonality)
3. Seasonal ARIMA (SARIMAX with Box-Jenkins parameterizations from Phase 3)
4. XGBoost: Advanced gradient boosted regression trees with recursive multi-step forecasting
5. Kalman-filtered COVID sensitivity training
6. Multi-region automated evaluation suite
"""

from itertools import product
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import xgboost as xgb

from src.evaluation import calculate_metrics, chronological_train_test_split

logger = logging.getLogger(__name__)

# Feature column definitions for XGBoost tabular time-series features
XGB_FEATURE_COLS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_8",
    "lag_13",
    "lag_26",
    "lag_52",
    "rolling_mean_4",
    "rolling_std_4",
    "rolling_mean_13",
    "rolling_std_13",
    "rolling_mean_52",
    "week_of_year",
    "sin_week_annual",
    "cos_week_annual",
    "sin_week_semi",
    "cos_week_semi",
]



DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 150,
    "max_depth": 3,
    "learning_rate": 0.10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}


def build_xgboost_features(series: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Constructs lagged, rolling statistical, and cyclical calendar features.

    All features strictly use past information without future lookahead:
    - Autoregressive lags: 1, 2, 3, 4, 8, 13, 26, 52
    - Rolling window statistics shifted by 1: mean & std over 4, 13, and 52 weeks
    - Epidemiological calendar harmonics: sin/cos annual (52.1775w) and semi-annual cycles

    Returns:
        (X, y) tuple with complete (non-NaN) rows.
    """
    df = pd.DataFrame({"target": series.copy()})

    # 1. Autoregressive lags
    for lag in [1, 2, 3, 4, 8, 13, 26, 52]:
        df[f"lag_{lag}"] = df["target"].shift(lag)

    # 2. Rolling window statistics strictly shifted by 1 week
    shifted = df["target"].shift(1)
    df["rolling_mean_4"] = shifted.rolling(window=4).mean()
    df["rolling_std_4"] = shifted.rolling(window=4).std()
    df["rolling_mean_13"] = shifted.rolling(window=13).mean()
    df["rolling_std_13"] = shifted.rolling(window=13).std()
    df["rolling_mean_52"] = shifted.rolling(window=52).mean()

    # 3. Calendar & Fourier cyclical harmonics
    weeks = df.index.isocalendar().week.astype(float)
    df["week_of_year"] = weeks
    df["sin_week_annual"] = np.sin(2 * np.pi * weeks / 52.1775)
    df["cos_week_annual"] = np.cos(2 * np.pi * weeks / 52.1775)
    df["sin_week_semi"] = np.sin(4 * np.pi * weeks / 52.1775)
    df["cos_week_semi"] = np.cos(4 * np.pi * weeks / 52.1775)

    clean_df = df.dropna().copy()
    X = clean_df[XGB_FEATURE_COLS]
    y = clean_df["target"]
    return X, y


def fit_predict_xgboost(
    train: pd.Series,
    horizon: int,
    params: Optional[Dict[str, Any]] = None,
    return_model: bool = False,
) -> Tuple[pd.Series, Any]:
    """Fits XGBoost on engineered features and generates recursive multi-step h-step ahead forecasts.

    To forecast h steps into the future without data leakage:
    - At step 1, features are computed from actual training history.
    - At step k > 1, autoregressive lags and rolling windows are computed using the model's
      own previously generated point predictions.
    - Calendar/harmonic features for step k are evaluated from the calendar timestamp of step k.

    Returns:
        (pred_series, fitted_model) tuple.
    """
    model_params = DEFAULT_XGB_PARAMS.copy()
    if params:
        model_params.update(params)

    X_train, y_train = build_xgboost_features(train)
    model = xgb.XGBRegressor(**model_params)
    model.fit(X_train, y_train)

    current_series = train.copy()
    forecast_values = []
    test_dates = pd.date_range(train.index[-1] + pd.Timedelta(days=7), periods=horizon, freq="W-SAT")

    for dt in test_dates:
        feat_row = {}
        for lag in [1, 2, 3, 4, 8, 13, 26, 52]:
            feat_row[f"lag_{lag}"] = float(current_series.iloc[-lag])
        feat_row["rolling_mean_4"] = float(current_series.iloc[-4:].mean())
        feat_row["rolling_std_4"] = float(current_series.iloc[-4:].std())
        feat_row["rolling_mean_13"] = float(current_series.iloc[-13:].mean())
        feat_row["rolling_std_13"] = float(current_series.iloc[-13:].std())
        feat_row["rolling_mean_52"] = float(current_series.iloc[-52:].mean())

        woy = float(dt.isocalendar().week)
        feat_row["week_of_year"] = woy
        feat_row["sin_week_annual"] = np.sin(2 * np.pi * woy / 52.1775)
        feat_row["cos_week_annual"] = np.cos(2 * np.pi * woy / 52.1775)
        feat_row["sin_week_semi"] = np.sin(4 * np.pi * woy / 52.1775)
        feat_row["cos_week_semi"] = np.cos(4 * np.pi * woy / 52.1775)

        X_step = pd.DataFrame([feat_row])[XGB_FEATURE_COLS]
        y_pred = float(model.predict(X_step)[0])
        forecast_values.append(y_pred)
        current_series = pd.concat([current_series, pd.Series([y_pred], index=[dt])])

    pred = pd.Series(forecast_values, index=test_dates, name="XGBoost")
    return pred, model


def tune_xgboost_hyperparameters(
    train_series: pd.Series,
    val_horizon: int = 52,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Performs chronological grid search validation to tune XGBoost hyperparameters.

    Splits train_series into:
      - Inner training: train_series[:-val_horizon]
      - Inner validation: train_series[-val_horizon:] (e.g., 2022–2023 season)
    Evaluates recursive multi-step forecasts over the validation horizon.
    """
    if param_grid is None:
        param_grid = {
            "n_estimators": [100, 150, 200],
            "max_depth": [3, 4, 5],
            "learning_rate": [0.03, 0.05, 0.10],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        }

    inner_train = train_series.iloc[:-val_horizon]
    inner_val = train_series.iloc[-val_horizon:]

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in product(*values)]

    records = []
    for params in combinations:
        p = params.copy()
        p["random_state"] = random_state
        p["n_jobs"] = -1

        pred, _ = fit_predict_xgboost(inner_train, horizon=val_horizon, params=p)
        metrics = calculate_metrics(inner_val, pred)

        row = dict(params)
        row["val_mae"] = metrics["mae"]
        row["val_mse"] = metrics["mse"]
        row["val_rmse"] = metrics["rmse"]
        row["val_mfe_bias"] = metrics["mfe_bias"]
        records.append(row)

    results_df = pd.DataFrame(records).sort_values("val_rmse").reset_index(drop=True)
    best_row = results_df.iloc[0].to_dict()
    best_clean = {k: best_row[k] for k in param_grid.keys()}
    if "n_estimators" in best_clean:
        best_clean["n_estimators"] = int(best_clean["n_estimators"])
    if "max_depth" in best_clean:
        best_clean["max_depth"] = int(best_clean["max_depth"])
    best_clean["random_state"] = random_state
    best_clean["n_jobs"] = -1

    return best_clean, results_df


def fit_predict_naive(train: pd.Series, horizon: int) -> pd.Series:
    """Naive Benchmark: Forecasts all future points as the last observed training value."""
    last_val = train.iloc[-1]
    test_dates = pd.date_range(train.index[-1] + pd.Timedelta(days=7), periods=horizon, freq="W-SAT")
    return pd.Series(last_val, index=test_dates, name="Naive")


def fit_predict_seasonal_naive(train: pd.Series, horizon: int, period: int = 52) -> pd.Series:
    """Seasonal Naive Benchmark: Repeats the exact values observed in the preceding annual cycle."""
    if len(train) < period:
        raise ValueError(f"Train series length ({len(train)}) must be at least period ({period}).")
    
    # Preceding seasonal cycle
    cycle_vals = train.iloc[-period:].values
    # Repeat cycle as many times as needed to cover horizon
    reps = int(np.ceil(horizon / period))
    repeated_vals = np.tile(cycle_vals, reps)[:horizon]

    test_dates = pd.date_range(train.index[-1] + pd.Timedelta(days=7), periods=horizon, freq="W-SAT")
    return pd.Series(repeated_vals, index=test_dates, name="Seasonal_Naive")


def fit_predict_holt_winters(
    train: pd.Series,
    horizon: int,
    period: int = 52,
    trend: str = "add",
    seasonal: str = "add",
    damped_trend: bool = True,
) -> Tuple[pd.Series, Any]:
    """Fits Holt-Winters Triple Exponential Smoothing model and produces h-step ahead forecasts."""
    hw = ExponentialSmoothing(
        train,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=period,
        damped_trend=damped_trend,
    )
    hw_fit = hw.fit()
    pred = hw_fit.forecast(horizon)
    pred.name = "Holt_Winters"
    return pred, hw_fit


def fit_predict_sarima(
    train: pd.Series,
    horizon: int,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (0, 1, 1, 52),
    mask_covid: bool = False,
    covid_mask: Optional[pd.Series] = None,
    maxiter: int = 50,
) -> Tuple[pd.Series, pd.DataFrame, Any]:
    """Fits SARIMA model and returns point forecasts and prediction confidence intervals.

    If mask_covid=True, COVID disruption weeks are set to NaN. The State Space
    Kalman Filter seamlessly evaluates likelihood over missing observations.
    """
    train_series = train.copy()
    if mask_covid and covid_mask is not None:
        common_idx = train_series.index.intersection(covid_mask.index)
        mask_flags = covid_mask.loc[common_idx]
        train_series.loc[mask_flags[mask_flags].index] = np.nan

    model = SARIMAX(
        train_series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fit_res = model.fit(disp=False, maxiter=maxiter)
    forecast_res = fit_res.get_forecast(steps=horizon)

    pred_mean = forecast_res.predicted_mean
    pred_mean.name = f"SARIMA_{order}x{seasonal_order[:3]}"

    # Prediction intervals (80% and 95%)
    conf_int = forecast_res.conf_int(alpha=0.05)
    conf_int.columns = ["ci_lower_95", "ci_upper_95"]

    return pred_mean, conf_int, fit_res


def evaluate_candidate_models_on_series(
    series: pd.Series,
    split_date: str = "2023-09-30",
    test_end: str = "2024-09-28",
    covid_mask: Optional[pd.Series] = None,
) -> Tuple[pd.DataFrame, Dict[str, pd.Series], pd.Series]:
    """Fits and evaluates candidate models on a single time series across out-of-sample test horizon.

    Models Evaluated:
    1. Naive (Baseline)
    2. Seasonal Naive (Baseline, s=52)
    3. Holt-Winters Additive Damped (s=52)
    4. SARIMA(1,1,1)x(0,1,1,52) (Phase 3 Candidate 1)
    5. SARIMA(2,1,1)x(1,1,1,52) (Phase 3 Candidate 2)
    6. SARIMA(1,1,0)x(0,1,1,52) (Parsimonious AR Candidate)
    7. XGBoost (Advanced Gradient Boosted Regression)
    """
    train, test = chronological_train_test_split(series, split_date=split_date, test_end=test_end)
    horizon = len(test)

    predictions = {}

    # 1. Naive
    pred_naive = fit_predict_naive(train, horizon)
    pred_naive.index = test.index
    predictions["Naive"] = pred_naive

    # 2. Seasonal Naive
    pred_snaive = fit_predict_seasonal_naive(train, horizon, period=52)
    pred_snaive.index = test.index
    predictions["Seasonal_Naive"] = pred_snaive

    # 3. Holt-Winters
    pred_hw, _ = fit_predict_holt_winters(train, horizon, period=52, trend="add", seasonal="add", damped_trend=True)
    pred_hw.index = test.index
    predictions["Holt_Winters"] = pred_hw

    # 4. SARIMA (1,1,1)x(0,1,1,52)
    pred_sar1, _, _ = fit_predict_sarima(train, horizon, order=(1, 1, 1), seasonal_order=(0, 1, 1, 52))
    pred_sar1.index = test.index
    predictions["SARIMA(1,1,1)(0,1,1)"] = pred_sar1

    # 5. SARIMA (2,1,1)x(1,1,1,52)
    pred_sar2, _, _ = fit_predict_sarima(train, horizon, order=(2, 1, 1), seasonal_order=(1, 1, 1, 52))
    pred_sar2.index = test.index
    predictions["SARIMA(2,1,1)(1,1,1)"] = pred_sar2

    # 6. SARIMA (1,1,0)x(0,1,1,52)
    pred_sar3, _, _ = fit_predict_sarima(train, horizon, order=(1, 1, 0), seasonal_order=(0, 1, 1, 52))
    pred_sar3.index = test.index
    predictions["SARIMA(1,1,0)(0,1,1)"] = pred_sar3

    # 7. XGBoost (Advanced Gradient Boosted Regression)
    pred_xgb, _ = fit_predict_xgboost(train, horizon)
    pred_xgb.index = test.index
    predictions["XGBoost"] = pred_xgb

    # Calculate metrics for each model
    records = []
    for model_name, pred_series in predictions.items():
        m = calculate_metrics(test, pred_series)
        records.append({
            "model": model_name,
            "mae": m["mae"],
            "mse": m["mse"],
            "rmse": m["rmse"],
            "mfe_bias": m["mfe_bias"],
            "rel_mae_pct": m["rel_mae_pct"],
        })

    eval_df = pd.DataFrame(records).sort_values("rmse").reset_index(drop=True)
    return eval_df, predictions, test


def evaluate_models_across_all_regions(
    df: pd.DataFrame,
    split_date: str = "2023-09-30",
    test_end: str = "2024-09-28",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, pd.Series]]]:
    """Evaluates the candidate model suite across all 11 jurisdictions."""
    regions = sorted(df["region_code"].unique())
    all_metrics = []
    all_predictions = {}

    for reg in regions:
        logger.info(f"Evaluating forecasting models for region: {reg}...")
        sub = df[df["region_code"] == reg].sort_values("week_end")
        series = sub.set_index(pd.to_datetime(sub["week_end"]))["weighted_ili"].asfreq("W-SAT")
        covid_mask = sub.set_index(pd.to_datetime(sub["week_end"]))["is_covid_anomaly"]

        eval_df, preds, test = evaluate_candidate_models_on_series(
            series,
            split_date=split_date,
            test_end=test_end,
            covid_mask=covid_mask,
        )
        eval_df["region_code"] = reg
        all_metrics.append(eval_df)
        all_predictions[reg] = preds

    combined_df = pd.concat(all_metrics, ignore_index=True)
    # Order columns
    cols = ["region_code", "model", "mae", "mse", "rmse", "mfe_bias", "rel_mae_pct"]
    combined_df = combined_df[cols]
    return combined_df, all_predictions
