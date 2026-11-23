"""Unit tests for data validation, cleaning, and quality checks."""

import unittest
import pandas as pd
import numpy as np
from src.validation import (
    validate_schema,
    identify_regions,
    check_missing_values,
    check_duplicates,
    check_invalid_values,
    check_temporal_continuity,
)
from src.cleaning import clean_ilinet_dataframe, HHS_METADATA


class TestValidationAndCleaning(unittest.TestCase):
    def setUp(self):
        # Create a synthetic mock conforming to raw Delphi FluView schema
        self.mock_raw_data = {
            "release_date": ["2023-01-15", "2023-01-22", "2023-01-15"],
            "region": ["nat", "nat", "hhs1"],
            "issue": [202302, 202303, 202302],
            "epiweek": [202301, 202302, 202301],
            "lag": [1, 1, 1],
            "num_ili": [500, 600, 50],
            "num_patients": [20000, 22000, 2000],
            "num_providers": [150, 155, 20],
            "wili": [2.5, 2.7, 2.5],
            "ili": [2.6, 2.8, 2.6],
        }
        self.mock_df = pd.DataFrame(self.mock_raw_data)

    def test_validate_schema_success(self):
        result = validate_schema(self.mock_df)
        self.assertTrue(result["schema_ok"])
        self.assertEqual(len(result["missing_columns"]), 0)

    def test_validate_schema_missing_column(self):
        bad_df = self.mock_df.drop(columns=["wili"])
        result = validate_schema(bad_df)
        self.assertFalse(result["schema_ok"])
        self.assertIn("wili", result["missing_columns"])

    def test_check_duplicates(self):
        # No duplicates in mock
        self.assertEqual(check_duplicates(self.mock_df)["duplicate_count"], 0)

        # Introduce duplicate
        dup_df = pd.concat([self.mock_df, self.mock_df.iloc[[0]]], ignore_index=True)
        dup_res = check_duplicates(dup_df)
        self.assertEqual(dup_res["duplicate_count"], 2)

    def test_check_invalid_values(self):
        valid_res = check_invalid_values(self.mock_df)
        self.assertTrue(valid_res["valid"])

        # Add invalid wili (> 100%)
        invalid_df = self.mock_df.copy()
        invalid_df.loc[0, "wili"] = 150.0
        bad_res = check_invalid_values(invalid_df)
        self.assertFalse(bad_res["valid"])

    def test_clean_dataframe(self):
        cleaned = clean_ilinet_dataframe(self.mock_df)
        self.assertIn("region_name", cleaned.columns)
        self.assertIn("weighted_ili", cleaned.columns)
        self.assertIn("week_start", cleaned.columns)
        self.assertIn("week_end", cleaned.columns)
        self.assertIn("season", cleaned.columns)
        self.assertEqual(cleaned.loc[cleaned["region_code"] == "nat", "region_name"].iloc[0], "US National")
        self.assertEqual(cleaned.loc[cleaned["region_code"] == "hhs1", "region_name"].iloc[0], "HHS Region 1 (Boston)")


if __name__ == "__main__":
    unittest.main()
