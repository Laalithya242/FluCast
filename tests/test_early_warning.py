"""Unit tests for the early-warning system and dynamic baseline module."""

import unittest
import numpy as np
import pandas as pd
from src.early_warning import (
    apply_early_warning_states,
    compute_empirical_dynamic_baseline,
    evaluate_season_early_warning,
    fit_serfling_dynamic_baseline,
)


class TestEarlyWarningSystem(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 156  # 3 full seasons
        dates = pd.date_range("2021-10-02", periods=n, freq="W-SAT")
        weeks = [d.isocalendar()[1] for d in dates]
        seasons = ["2021-2022"] * 52 + ["2022-2023"] * 52 + ["2023-2024"] * 52

        # Create seasonal sinusoidal pattern with winter peak and summer trough
        t = np.arange(n)
        seasonal = 2.0 * np.sin(2 * np.pi * (weeks - np.array(40)) / 52.0) + 3.0
        noise = 0.2 * np.random.randn(n)
        ili = np.maximum(0.5, seasonal + noise)

        self.df = pd.DataFrame({
            "region_code": ["nat"] * n,
            "region_name": ["US National"] * n,
            "week_end": dates.strftime("%Y-%m-%d"),
            "week": weeks,
            "season": seasons,
            "weighted_ili": ili,
            "is_covid_anomaly": [False] * n,
        })

    def test_serfling_baseline_computation(self):
        scored_df, meta = fit_serfling_dynamic_baseline(self.df, target_col="weighted_ili")

        self.assertEqual(len(scored_df), len(self.df))
        self.assertIn("baseline", scored_df.columns)
        self.assertIn("watch_threshold", scored_df.columns)
        self.assertIn("alert_threshold", scored_df.columns)
        self.assertGreater(meta["residual_sigma"], 0.0)

        # Mathematical sanity: baseline < watch_threshold < alert_threshold
        self.assertTrue((scored_df["watch_threshold"] > scored_df["baseline"]).all())
        self.assertTrue((scored_df["alert_threshold"] > scored_df["watch_threshold"]).all())

    def test_empirical_baseline_computation(self):
        scored_df, meta = compute_empirical_dynamic_baseline(self.df, target_col="weighted_ili")

        self.assertEqual(len(scored_df), len(self.df))
        self.assertTrue((scored_df["watch_threshold"] > scored_df["baseline"]).all())
        self.assertTrue((scored_df["alert_threshold"] > scored_df["watch_threshold"]).all())

    def test_persistence_rule_logic(self):
        # Construct controlled synthetic test case
        # Week 0: Below Watch -> Normal
        # Week 1: Above Watch, below Alert -> Watch
        # Week 2: Above Alert (1st week) -> Watch (Persistence pending)
        # Week 3: Above Alert (2nd week) -> Alert (Confirmed)
        # Week 4: Below Alert -> Normal/Watch

        test_data = pd.DataFrame({
            "week_end": pd.date_range("2023-01-07", periods=5, freq="W-SAT").strftime("%Y-%m-%d"),
            "baseline": [1.0, 1.0, 1.0, 1.0, 1.0],
            "watch_threshold": [2.0, 2.0, 2.0, 2.0, 2.0],
            "alert_threshold": [3.0, 3.0, 3.0, 3.0, 3.0],
            "baseline_residual_std": [0.5, 0.5, 0.5, 0.5, 0.5],
            "weighted_ili": [1.5, 2.5, 3.5, 3.8, 1.2],
        })

        result = apply_early_warning_states(test_data, persistence_k=2)

        expected_states = ["Normal", "Watch", "Watch", "Alert", "Normal"]
        self.assertEqual(result["state"].tolist(), expected_states)

    def test_season_evaluation_and_lead_time(self):
        # Season with 10 weeks, peak at week 8, alert starts at week 5
        dates = pd.date_range("2022-10-01", periods=10, freq="W-SAT")
        s_df = pd.DataFrame({
            "season": ["2022-2023"] * 10,
            "week_end": dates.strftime("%Y-%m-%d"),
            "week": list(range(40, 50)),
            "weighted_ili": [1.0, 1.5, 2.0, 2.5, 3.5, 4.0, 5.0, 6.0, 4.5, 2.0],
            "state": ["Normal", "Normal", "Watch", "Watch", "Alert", "Alert", "Alert", "Alert", "Alert", "Watch"],
            "is_covid_anomaly": [False] * 10,
        })

        metrics = evaluate_season_early_warning(s_df)

        self.assertEqual(metrics["season"], "2022-2023")
        self.assertEqual(metrics["peak_week"], 47)  # index 7 has value 6.0
        self.assertEqual(metrics["first_alert_week"], 44)  # index 4 has first Alert
        # Lead time: index 7 date - index 4 date = 3 weeks
        self.assertEqual(metrics["lead_time_weeks"], 3)
        self.assertEqual(metrics["classification"], "True Positive (Timely Early Warning)")


if __name__ == "__main__":
    unittest.main()
