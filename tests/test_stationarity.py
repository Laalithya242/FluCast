"""Unit tests for stationarity, differencing, and cross-correlation modules."""

import unittest
import numpy as np
import pandas as pd
from src.time_series_stats import (
    run_adf_test,
    run_kpss_test,
    apply_differencing,
    compute_acf_pacf_values,
)
from src.cross_correlation import (
    build_regional_pivot_table,
    compute_cross_region_correlation,
    compute_lead_lag_ccf,
    analyze_all_lead_lags_vs_benchmark,
)


class TestStationarityAndCorrelation(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 120
        dates = pd.date_range("2020-01-04", periods=n, freq="W-SAT")
        # Stationary white noise series
        self.stationary_series = pd.Series(np.random.randn(n), index=dates)
        # Non-stationary random walk with trend
        self.random_walk = pd.Series(np.cumsum(np.random.randn(n)) + 0.1 * np.arange(n), index=dates)

        # Mock multi-region dataframe with 4 full cycles (208 weeks)
        dates_sub = pd.date_range("2020-01-04", periods=208, freq="W-SAT")
        t = np.arange(208)
        s1 = 2.0 * np.sin(2 * np.pi * t / 52) + 2.0
        # s2 lags s1 by 2 weeks
        s2 = 2.0 * np.sin(2 * np.pi * (t - 2) / 52) + 2.0

        rows = []
        for i, d in enumerate(dates_sub):
            rows.append({
                "region_code": "nat",
                "week_end": d.strftime("%Y-%m-%d"),
                "weighted_ili": s1[i],
            })
            rows.append({
                "region_code": "hhs1",
                "week_end": d.strftime("%Y-%m-%d"),
                "weighted_ili": s2[i],
            })
        self.mock_df = pd.DataFrame(rows)

    def test_adf_test_stationary(self):
        res = run_adf_test(self.stationary_series)
        self.assertTrue(res["is_stationary"])
        self.assertLess(res["p_value"], 0.05)

    def test_kpss_test(self):
        res = run_kpss_test(self.stationary_series)
        self.assertTrue(res["is_stationary"])

    def test_apply_differencing(self):
        diff1 = apply_differencing(self.random_walk, d=1, D=0)
        self.assertEqual(len(diff1), len(self.random_walk) - 1)
        res_diff = run_adf_test(diff1)
        self.assertTrue(res_diff["is_stationary"])

    def test_acf_pacf_computation(self):
        acf_vals, pacf_vals, conf = compute_acf_pacf_values(self.stationary_series, nlags=10)
        self.assertEqual(len(acf_vals), 11)
        self.assertEqual(len(pacf_vals), 11)
        self.assertGreater(conf, 0)

    def test_cross_correlation_lead_lag(self):
        pivot = build_regional_pivot_table(self.mock_df)
        self.assertIn("nat", pivot.columns)
        self.assertIn("hhs1", pivot.columns)

        # In our mock, s2 lags s1 (nat) by 2 weeks -> nat leads hhs1 by 2 weeks
        ccf = compute_lead_lag_ccf(pivot["nat"], pivot["hhs1"], max_lag=4)
        best_lag = ccf.loc[ccf["cross_correlation"].idxmax(), "lag"]
        self.assertEqual(best_lag, 2)


if __name__ == "__main__":
    unittest.main()
