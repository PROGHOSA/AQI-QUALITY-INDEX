"""Unit tests for data cleaning, deduplication, outlier filtering, and aggregation."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAS_PANDAS = importlib.util.find_spec("pandas") is not None

if HAS_PANDAS:
    import pandas as pd

    from src.preprocessing import (
        clean_outliers_and_invalid,
        compute_daily_city_aggregates,
        compute_monthly_city_aggregates,
        impute_missing_values,
        normalize_columns,
        parse_dates_and_deduplicate,
    )


@unittest.skipUnless(HAS_PANDAS, "pandas is required for preprocessing tests")
class TestPreprocessingPipeline(unittest.TestCase):
    """Test core preprocessing stages on synthetic CPCB-style edge-case inputs."""

    def _make_sample_raw(self) -> "pd.DataFrame":
        dates = pd.date_range("2024-01-01", periods=45, freq="D")
        rows = []
        for idx, dt in enumerate(dates):
            rows.append(
                {
                    "Timestamp": dt.strftime("%Y-%m-%d 09:00:00"),
                    "City": "Bangalore" if idx % 2 == 0 else "Bengaluru",
                    "StationName": "BTM Layout",
                    "PM2_5": 35.0 + (idx % 7),
                    "PM10": 72.0 + (idx % 10),
                    "NO2": 28.0,
                    "SO2": 10.0,
                    "CO": 0.9,
                    "O3": 32.0,
                    "AQI": 78.0 + (idx % 8),
                }
            )
        # Inject duplicate station-date record, negative reading, extreme glitch, and missing value
        rows.append(
            {
                "Timestamp": "2024-01-05 18:00:00",
                "City": "Bengaluru",
                "StationName": "BTM Layout",
                "PM2_5": 45.0,
                "PM10": 80.0,
                "NO2": 30.0,
                "SO2": 12.0,
                "CO": 1.1,
                "O3": 34.0,
                "AQI": 86.0,
            }
        )
        rows[2]["PM2_5"] = -25.0  # Invalid negative sensor value
        rows[10]["PM2_5"] = 2500.0  # Out-of-bounds physical spike
        rows[15]["PM2_5"] = np.nan  # Missing reading
        return pd.DataFrame(rows)

    def test_normalize_and_deduplicate(self) -> None:
        raw = self._make_sample_raw()
        norm = normalize_columns(raw)
        self.assertIn("date", norm.columns)
        self.assertIn("PM2.5", norm.columns)
        self.assertTrue((norm["city"] == "Bengaluru").all())

        deduped, merged_count = parse_dates_and_deduplicate(norm)
        self.assertEqual(merged_count, 1)
        self.assertEqual(len(deduped), 45)
        self.assertTrue(isinstance(deduped.index, pd.DatetimeIndex))

    def test_outlier_cleaning_imputation_and_aggregates(self) -> None:
        raw = self._make_sample_raw()
        norm = normalize_columns(raw)
        deduped, _ = parse_dates_and_deduplicate(norm)
        cleaned, outlier_counts = clean_outliers_and_invalid(deduped)

        self.assertGreaterEqual(outlier_counts["PM2.5"], 2)
        self.assertTrue(pd.isna(cleaned.iloc[2]["PM2.5"]))
        self.assertTrue(pd.isna(cleaned.iloc[10]["PM2.5"]))

        imputed = impute_missing_values(cleaned)
        self.assertEqual(int(imputed["PM2.5"].isna().sum()), 0)

        daily = compute_daily_city_aggregates(imputed)
        self.assertEqual(len(daily), 45)
        self.assertIn("AQI_Bucket", daily.columns)
        self.assertTrue(daily["AQI_Bucket"].notna().all())

        monthly = compute_monthly_city_aggregates(daily)
        self.assertEqual(len(monthly), 2)  # Jan + Feb 2024
        self.assertIn("aqi_mean", monthly.columns)
        self.assertIn("AQI_Bucket", monthly.columns)


if __name__ == "__main__":
    unittest.main()
