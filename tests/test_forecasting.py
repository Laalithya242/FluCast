"""Unit tests for forecasting models and evaluation module."""

import unittest
import numpy as np
import pandas as pd
from src.evaluation import (
    calculate_metrics,
    chronological_train_test_split,
    compute_residual_diagnostics,
)
from src.models import (
    XGB_FEATURE_COLS,
    build_xgboost_features,
    fit_predict_holt_winters,
    fit_predict_naive,
    fit_predict_sarima,
    fit_predict_seasonal_naive,
    fit_predict_xgboost,
    tune_xgboost_hyperparameters,
)


class TestForecastingAndEvaluation(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 156  # 3 full annual seasons of 52 weeks
        dates = pd.date_range("2020-01-04", periods=n, freq="W-SAT")
        t = np.arange(n)
        # Synthetic seasonal time series
        seasonal = 2.0 * np.sin(2 * np.pi * t / 52) + 2.5
        noise = 0.1 * np.random.randn(n)
        y = np.maximum(0.1, seasonal + noise)
        self.series = pd.Series(y, index=dates)

    def test_chronological_split(self):
        train, test = chronological_train_test_split(self.series, split_date="2021-12-25", test_end="2022-12-24")
        self.assertGreater(len(train), 50)
        self.assertGreater(len(test), 50)
        self.assertLess(train.index.max(), test.index.min())

    def test_calculate_metrics(self):
        actual = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2022-01-01", periods=3, freq="W"))
        pred = pd.Series([1.1, 1.9, 3.2], index=pd.date_range("2022-01-01", periods=3, freq="W"))
        m = calculate_metrics(actual, pred)
        self.assertIn("mae", m)
        self.assertIn("rmse", m)
        self.assertAlmostEqual(m["mae"], 0.1333, places=3)

    def test_baselines(self):
        train = self.series.iloc[:104]
        h = 20
        naive_pred = fit_predict_naive(train, h)
        snaive_pred = fit_predict_seasonal_naive(train, h, period=52)

        self.assertEqual(len(naive_pred), h)
        self.assertEqual(len(snaive_pred), h)
        self.assertEqual(naive_pred.iloc[0], train.iloc[-1])

    def test_holt_winters(self):
        train = self.series.iloc[:104]
        h = 10
        pred_hw, fit_obj = fit_predict_holt_winters(train, h, period=52)
        self.assertEqual(len(pred_hw), h)
        self.assertGreater(pred_hw.iloc[0], 0)

    def test_residual_diagnostics(self):
        actual = self.series.iloc[104:130]
        pred = actual + np.random.randn(len(actual)) * 0.05
        diag = compute_residual_diagnostics(actual, pred, lags=5)
        self.assertIn("ljung_box_stat", diag)
        self.assertIn("ljung_box_pvalue", diag)

    def test_xgboost_feature_generation(self):
        X, y = build_xgboost_features(self.series)
        self.assertEqual(list(X.columns), XGB_FEATURE_COLS)
        self.assertEqual(len(X), len(self.series) - 52)
        self.assertEqual(len(y), len(self.series) - 52)
        self.assertEqual(X.isna().sum().sum(), 0)
        self.assertEqual(y.isna().sum(), 0)

    def test_xgboost_recursive_forecast(self):
        train = self.series.iloc[:104]
        h = 20
        pred_xgb, model = fit_predict_xgboost(
            train,
            horizon=h,
            params={"n_estimators": 20, "max_depth": 2, "n_jobs": 1},
        )
        self.assertEqual(len(pred_xgb), h)
        self.assertFalse(pred_xgb.isna().any())
        self.assertEqual(pred_xgb.name, "XGBoost")
        self.assertGreater(pred_xgb.iloc[0], 0)

    def test_xgboost_tuning(self):
        train = self.series.iloc[:104]
        grid = {"n_estimators": [10, 20], "max_depth": [2]}
        best_p, res_df = tune_xgboost_hyperparameters(train, val_horizon=10, param_grid=grid)
        self.assertIn("n_estimators", best_p)
        self.assertIn("max_depth", best_p)
        self.assertEqual(len(res_df), 2)
        self.assertIn("val_rmse", res_df.columns)


if __name__ == "__main__":
    unittest.main()

