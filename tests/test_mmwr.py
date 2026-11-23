"""Unit tests for MMWR week and season calculations."""

import unittest
from datetime import date
from src.mmwr import (
    epiweek_to_dates,
    epiweek_to_season,
    get_total_mmwr_weeks,
    is_covid_disrupted_period,
)


class TestMMWRUtils(unittest.TestCase):
    def test_2014_53_weeks(self):
        self.assertEqual(get_total_mmwr_weeks(2014), 53)
        self.assertEqual(get_total_mmwr_weeks(2015), 52)
        self.assertEqual(get_total_mmwr_weeks(2020), 53)

    def test_epiweek_to_dates(self):
        # 2010 Week 40
        start, end = epiweek_to_dates(201040)
        self.assertEqual(start, date(2010, 10, 3))
        self.assertEqual(end, date(2010, 10, 9))
        self.assertEqual((end - start).days, 6)

        # 2024 Week 1
        start_24, end_24 = epiweek_to_dates(202401)
        self.assertEqual(start_24, date(2023, 12, 31))
        self.assertEqual(end_24, date(2024, 1, 6))

    def test_seasons(self):
        self.assertEqual(epiweek_to_season(201040), "2010-2011")
        self.assertEqual(epiweek_to_season(201101), "2010-2011")
        self.assertEqual(epiweek_to_season(201139), "2010-2011")
        self.assertEqual(epiweek_to_season(201140), "2011-2012")

    def test_covid_anomaly_period(self):
        self.assertTrue(is_covid_disrupted_period(202012))
        self.assertTrue(is_covid_disrupted_period(202040))
        self.assertTrue(is_covid_disrupted_period(202130))
        self.assertFalse(is_covid_disrupted_period(201940))
        self.assertFalse(is_covid_disrupted_period(202240))


if __name__ == "__main__":
    unittest.main()
