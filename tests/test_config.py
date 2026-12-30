"""Unit tests for CPCB NAQI calculations and domain configuration helpers."""

from __future__ import annotations

import unittest

from src.config import (
    assign_aqi_bucket,
    compute_cpcb_aqi,
    compute_sub_index,
    get_imd_season,
)


class TestCPCBConfig(unittest.TestCase):
    """Verify official CPCB NAQI sub-index, composite rules, and seasons."""

    def test_sub_index_linear_interpolation(self) -> None:
        self.assertAlmostEqual(compute_sub_index("PM2.5", 0.0), 0.0, places=2)
        self.assertAlmostEqual(compute_sub_index("PM2.5", 30.0), 50.0, places=2)
        self.assertAlmostEqual(compute_sub_index("PM2.5", 110.0), 267.0, places=2)
        self.assertEqual(compute_sub_index("PM2.5", 750.0), 500.0)
        self.assertIsNone(compute_sub_index("PM2.5", -5.0))

    def test_composite_aqi_requires_three_pollutants_and_particulate(self) -> None:
        # Missing particulate -> invalid
        aqi, dom = compute_cpcb_aqi({"NO2": 40.0, "SO2": 20.0, "CO": 1.0})
        self.assertIsNone(aqi)
        self.assertIsNone(dom)

        # Only two pollutants -> invalid
        aqi2, dom2 = compute_cpcb_aqi({"PM2.5": 80.0, "NO2": 40.0})
        self.assertIsNone(aqi2)
        self.assertIsNone(dom2)

        # Valid 3 pollutants with PM2.5 dominant
        aqi3, dom3 = compute_cpcb_aqi({"PM2.5": 110.0, "PM10": 210.0, "NO2": 55.0})
        self.assertEqual(aqi3, 267.0)
        self.assertEqual(dom3, "PM2.5")

    def test_assign_aqi_bucket_all_categories(self) -> None:
        self.assertEqual(assign_aqi_bucket(25), "Good")
        self.assertEqual(assign_aqi_bucket(75), "Satisfactory")
        self.assertEqual(assign_aqi_bucket(150), "Moderate")
        self.assertEqual(assign_aqi_bucket(250), "Poor")
        self.assertEqual(assign_aqi_bucket(350), "Very Poor")
        self.assertEqual(assign_aqi_bucket(450), "Severe")
        self.assertIsNone(assign_aqi_bucket(None))

    def test_imd_seasons(self) -> None:
        self.assertEqual(get_imd_season(1), "Winter")
        self.assertEqual(get_imd_season(4), "Summer")
        self.assertEqual(get_imd_season(8), "Monsoon")
        self.assertEqual(get_imd_season(11), "Post-Monsoon")


if __name__ == "__main__":
    unittest.main()
