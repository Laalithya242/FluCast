"""Unit tests for statistical summary and decomposition module."""

import unittest
import numpy as np
import pandas as pd
from src.decomposition import (
    compute_descriptive_statistics,
    extract_region_series,
    compute_season_peak_metrics,
    perform_stl_decomposition,
    calculate_variance_explained,
)


class TestDecomposition(unittest.TestCase):
    def setUp(self):
        # Create a synthetic weekly dataset with known properties
        dates = pd.date_range("2020-01-04", periods=104, freq="W-SAT")
        n = len(dates)
        t = np.arange(n)
        # Periodic 52-week sine wave + linear drift + small noise
        seasonal = 2.0 * np.sin(2 * np.pi * t / 52)
        trend = 0.01 * t + 1.5
        noise = 0.1 * np.random.randn(n)
        y = np.maximum(0.1, trend + seasonal + noise)

        self.df = pd.DataFrame({
            "region_code": ["nat"] * n,
            "region_name": ["US National"] * n,
            "week_end": dates.strftime("%Y-%m-%d"),
            "year": [d.year for d in dates],
            "week": [int(d.strftime("%U")) + 1 for d in dates],
            "season": ["2019-2020"] * 52 + ["2020-2021"] * 52,
            "weighted_ili": y,
            "unweighted_ili": y * 1.02,
            "num_ili": (y * 500).astype(int),
            "total_patients": [25000] * n,
            "num_providers": [200] * n,
            "is_covid_anomaly": [False] * 52 + [True] * 52,
        })

    def test_compute_descriptive_statistics(self):
        stats = compute_descriptive_statistics(self.df)
        self.assertIn("weighted_ili", stats.index)
        self.assertEqual(stats.loc["weighted_ili", "count"], 104)
        self.assertGreater(stats.loc["weighted_ili", "mean"], 0)

    def test_extract_region_series(self):
        ts = extract_region_series(self.df, "nat")
        self.assertEqual(len(ts), 104)
        self.assertEqual(ts.index.freqstr, "W-SAT")

    def test_stl_decomposition(self):
        ts = extract_region_series(self.df, "nat")
        res = perform_stl_decomposition(ts, period=52, robust=True)
        self.assertEqual(len(res.trend), 104)
        self.assertEqual(len(res.seasonal), 104)
        self.assertEqual(len(res.resid), 104)

        var_info = calculate_variance_explained(res)
        self.assertIn("pct_seasonal", var_info)
        self.assertGreater(var_info["pct_seasonal"], 50.0)

    def test_compute_season_peaks(self):
        peaks = compute_season_peak_metrics(self.df, "nat")
        self.assertEqual(len(peaks), 2)
        self.assertIn("peak_weighted_ili", peaks.columns)


if __name__ == "__main__":
    unittest.main()
