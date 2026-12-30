"""Unit tests for chronological splitting, metrics, and forecast output shapes."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None

if HAS_PANDAS and HAS_SKLEARN:
    import pandas as pd

    from src.forecasting import (
        chronological_train_test_split,
        evaluate_predictions,
        forecast_city,
    )


@unittest.skipUnless(
    HAS_PANDAS and HAS_SKLEARN,
    "pandas and scikit-learn are required for forecasting tests",
)
class TestForecastingOutputs(unittest.TestCase):
    """Validate train/test split ordering, evaluation metrics, and forecast table schema."""

    def _make_city_history(self, days: int = 420) -> "pd.DataFrame":
        dates = pd.date_range("2023-01-01", periods=days, freq="D")
        doy = dates.dayofyear.to_numpy(dtype=float)
        aqi = 120.0 + 70.0 * np.cos(2.0 * np.pi * doy / 365.25) + np.sin(doy / 7.0) * 8.0
        pm25 = aqi * 0.45
        return pd.DataFrame(
            {
                "date": dates,
                "city": "Delhi",
                "AQI": np.round(np.clip(aqi, 20.0, 480.0), 1),
                "PM2.5": np.round(np.clip(pm25, 10.0, 350.0), 2),
            }
        )

    def test_chronological_split_preserves_order(self) -> None:
        df = self._make_city_history(120)[["date", "AQI"]].rename(columns={"AQI": "y"})
        train, test = chronological_train_test_split(df, test_periods=30)
        self.assertEqual(len(train), 90)
        self.assertEqual(len(test), 30)
        self.assertLess(train["date"].max(), test["date"].min())

    def test_evaluate_predictions_metrics(self) -> None:
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 310.0])
        metrics = evaluate_predictions(y_true, y_pred, target="AQI")
        self.assertAlmostEqual(metrics["mae"], 10.0, places=2)
        self.assertAlmostEqual(metrics["rmse"], 10.0, places=2)
        self.assertGreater(metrics["bucket_accuracy"], 0.0)

    def test_forecast_city_daily_and_monthly_shapes(self) -> None:
        df = self._make_city_history(760)
        expected_cols = [
            "date",
            "city",
            "target",
            "model_name",
            "yhat",
            "yhat_lower",
            "yhat_upper",
            "predicted_bucket",
        ]

        # Test daily forecast shape using ML_GradientBoosting (always available with sklearn)
        res_daily, metrics_daily = forecast_city(
            df=df,
            city="Delhi",
            target="AQI",
            horizon=30,
            test_days=60,
            freq="D",
            models=("ML_GradientBoosting",),
        )
        self.assertEqual(list(res_daily.forecast_df.columns), expected_cols)
        self.assertEqual(len(res_daily.forecast_df), 30)
        self.assertFalse(metrics_daily.empty)
        self.assertTrue((res_daily.forecast_df["yhat_lower"] <= res_daily.forecast_df["yhat"]).all())
        self.assertTrue((res_daily.forecast_df["yhat"] <= res_daily.forecast_df["yhat_upper"]).all())

        # Test monthly 6-month forecast shape
        res_monthly, _ = forecast_city(
            df=df,
            city="Delhi",
            target="PM2.5",
            horizon=6,
            test_days=6,
            freq="M",
            models=("ML_GradientBoosting",),
        )
        self.assertEqual(len(res_monthly.forecast_df), 6)
        self.assertTrue(res_monthly.forecast_df["predicted_bucket"].isna().all())


if __name__ == "__main__":
    unittest.main()
