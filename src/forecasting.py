"""Time-series forecasting for Indian city AQI and key pollutants (ARIMA/SARIMAX & Prophet)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    OUTPUT_FIGURES_DIR,
    OUTPUT_FORECASTS_DIR,
    POLLUTANT_BOUNDS,
    assign_aqi_bucket,
    ensure_project_dirs,
    setup_logging,
)
from src.preprocessing import load_processed_data  # noqa: E402

logger = logging.getLogger(__name__)

LAGS: tuple[int, ...] = (1, 2, 3, 7, 14, 30)
PRIMARY_MODELS: tuple[str, ...] = ("Prophet", "SARIMAX")
SUPPORTED_MODELS: tuple[str, ...] = ("Prophet", "SARIMAX", "ML_GradientBoosting")
DEFAULT_TARGETS: tuple[str, ...] = ("AQI", "PM2.5")

# Major Indian festival dates (2018-2030) driving acute post-monsoon particulate spikes
DIWALI_DATES: dict[int, str] = {
    2018: "2018-11-07",
    2019: "2019-10-27",
    2020: "2020-11-14",
    2021: "2021-11-04",
    2022: "2022-10-24",
    2023: "2023-11-12",
    2024: "2024-10-31",
    2025: "2025-10-20",
    2026: "2026-11-08",
    2027: "2027-10-29",
    2028: "2028-10-17",
    2029: "2029-11-05",
    2030: "2030-10-26",
}

HOLI_DATES: dict[int, str] = {
    2018: "2018-03-02",
    2019: "2019-03-21",
    2020: "2020-03-10",
    2021: "2021-03-29",
    2022: "2022-03-18",
    2023: "2023-03-08",
    2024: "2024-03-25",
    2025: "2025-03-14",
    2026: "2026-03-04",
    2027: "2027-03-22",
    2028: "2028-03-11",
    2029: "2029-03-01",
    2030: "2030-03-20",
}


@dataclass
class ForecastResult:
    """Container for a single city-target backtest, metrics, and future forecast."""

    city: str
    target: str
    model_name: str
    metrics: dict[str, float]
    backtest_df: pd.DataFrame
    forecast_df: pd.DataFrame
    stationarity: dict[str, Any] = field(default_factory=dict)


def _target_bounds(target: str) -> tuple[float, float]:
    """Return physical lower/upper bounds for clipping forecasted values."""
    return POLLUTANT_BOUNDS.get(target, (0.0, 500.0))


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target: str = "AQI",
) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE, R2, and CPCB category accuracy (when target is AQI).

    Args:
        y_true: Ground-truth series values.
        y_pred: Forecasted series values.
        target: Target column name (``AQI``, ``PM2.5``, etc.).

    Returns:
        Dictionary with ``rmse``, ``mae``, ``mape``, ``r2``, and ``bucket_accuracy``.
    """
    low, high = _target_bounds(target)
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), low, high)

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    nonzero = np.abs(y_t) > 1e-6
    mape = (
        float(np.mean(np.abs((y_t[nonzero] - y_p[nonzero]) / y_t[nonzero])) * 100.0)
        if np.any(nonzero)
        else 0.0
    )
    r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 else 0.0

    if target == "AQI":
        true_buckets = [assign_aqi_bucket(v) for v in y_t]
        pred_buckets = [assign_aqi_bucket(v) for v in y_p]
        bucket_acc = float(
            np.mean([tb == pb for tb, pb in zip(true_buckets, pred_buckets)]) * 100.0
        )
    else:
        bucket_acc = np.nan

    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape": round(mape, 2),
        "r2": round(r2, 3),
        "bucket_accuracy": round(bucket_acc, 2) if not np.isnan(bucket_acc) else np.nan,
    }


def prepare_target_series(
    df: pd.DataFrame,
    city: str,
    target: str = "AQI",
    freq: str = "D",
) -> pd.DataFrame:
    """Extract chronological city series at daily (``D``) or monthly (``M``) frequency.

    Args:
        df: Cleaned AQI DataFrame containing ``date``, ``city``, and ``target``.
        city: Target city name.
        target: Column to forecast (e.g., ``AQI``, ``PM2.5``).
        freq: ``D`` for daily or ``M`` for month-start monthly series.

    Returns:
        DataFrame with sorted ``date`` and ``y`` columns.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in dataset.")

    city_df = (
        df[df["city"] == city][["date", target]]
        .dropna(subset=[target])
        .sort_values("date")
        .copy()
    )
    if city_df.empty:
        raise ValueError(f"No valid observations for city='{city}', target='{target}'.")

    city_df["date"] = pd.to_datetime(city_df["date"])
    if freq.upper() == "M":
        monthly = (
            city_df.set_index("date")[target]
            .resample("MS")
            .mean()
            .interpolate(method="time")
            .reset_index()
            .rename(columns={target: "y"})
        )
        return monthly

    daily = (
        city_df.set_index("date")[target]
        .resample("D")
        .mean()
        .interpolate(method="time")
        .reset_index()
        .rename(columns={target: "y"})
    )
    return daily


def chronological_train_test_split(
    series_df: pd.DataFrame,
    test_periods: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a sorted time-series DataFrame chronologically without shuffling.

    Args:
        series_df: DataFrame with ``date`` and ``y`` columns sorted ascending.
        test_periods: Number of final steps held out for evaluation.

    Returns:
        Tuple of ``(train_df, test_df)``.
    """
    ordered = series_df.sort_values("date").reset_index(drop=True)
    if test_periods < 1 or test_periods >= len(ordered):
        raise ValueError(
            f"Invalid test_periods={test_periods} for series length {len(ordered)}."
        )
    train_df = ordered.iloc[:-test_periods].copy()
    test_df = ordered.iloc[-test_periods:].copy()
    return train_df, test_df


def check_stationarity_adf(series: pd.Series | np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Run Augmented Dickey-Fuller (ADF) unit-root test and determine differencing order.

    Args:
        series: Time-series values.
        alpha: Significance threshold for rejecting the unit-root null hypothesis.

    Returns:
        Dictionary with ADF statistic, p-value, lag order, stationarity boolean,
        and recommended non-seasonal differencing order ``d`` (0 or 1).
    """
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 20 or np.std(values) < 1e-8:
        return {
            "adf_statistic": None,
            "p_value": None,
            "lags_used": 0,
            "n_obs": int(len(values)),
            "is_stationary": True,
            "recommended_d": 0,
            "diff1_p_value": None,
        }

    try:
        from statsmodels.tsa.stattools import adfuller

        stat, p_val, used_lag, n_obs, crit_vals, _ = adfuller(values, autolag="AIC")
        is_stat = bool(p_val < alpha)
        recommended_d = 0 if is_stat else 1

        diff1_p_val: float | None = None
        if not is_stat and len(values) > 25:
            diff1 = np.diff(values)
            if np.std(diff1) > 1e-8:
                _, diff1_p_val, _, _, _, _ = adfuller(diff1, autolag="AIC")
                diff1_p_val = round(float(diff1_p_val), 5)

        return {
            "adf_statistic": round(float(stat), 4),
            "p_value": round(float(p_val), 5),
            "lags_used": int(used_lag),
            "n_obs": int(n_obs),
            "critical_value_5pct": round(float(crit_vals["5%"]), 4),
            "is_stationary": is_stat,
            "recommended_d": recommended_d,
            "diff1_p_value": diff1_p_val,
        }
    except ImportError:
        return {
            "adf_statistic": None,
            "p_value": None,
            "lags_used": 0,
            "n_obs": int(len(values)),
            "is_stationary": True,
            "recommended_d": 1,
            "diff1_p_value": None,
        }


def build_indian_aqi_holidays(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame | None:
    """Construct Prophet holiday/festival DataFrame for dates within ``[start_date, end_date]``.

    Includes Diwali smog windows (2 days pre-Diwali to 5 days post-Diwali),
    Dussehra / early stubble-burning onset, and Holi within the active window.
    """
    rows: list[dict[str, object]] = []
    for year in range(start_date.year - 1, end_date.year + 2):
        if year in DIWALI_DATES:
            diwali_dt = pd.Timestamp(DIWALI_DATES[year])
            if start_date - pd.Timedelta(days=7) <= diwali_dt <= end_date + pd.Timedelta(days=7):
                rows.append(
                    {
                        "holiday": "diwali_festival_window",
                        "ds": diwali_dt,
                        "lower_window": -2,
                        "upper_window": 5,
                    }
                )
            dussehra_dt = diwali_dt - pd.Timedelta(days=20)
            if start_date - pd.Timedelta(days=3) <= dussehra_dt <= end_date + pd.Timedelta(days=3):
                rows.append(
                    {
                        "holiday": "dussehra_post_monsoon_onset",
                        "ds": dussehra_dt,
                        "lower_window": -1,
                        "upper_window": 2,
                    }
                )
        if year in HOLI_DATES:
            holi_dt = pd.Timestamp(HOLI_DATES[year])
            if start_date - pd.Timedelta(days=2) <= holi_dt <= end_date + pd.Timedelta(days=2):
                rows.append(
                    {
                        "holiday": "holi_festival",
                        "ds": holi_dt,
                        "lower_window": 0,
                        "upper_window": 1,
                    }
                )

    if not rows:
        return None
    return pd.DataFrame(rows)


def _add_indian_seasonal_regressors(df: pd.DataFrame, date_col: str = "ds") -> pd.DataFrame:
    """Add Indian monsoon and winter-inversion indicator columns for Prophet."""
    out = df.copy()
    months = pd.to_datetime(out[date_col]).dt.month
    out["is_monsoon"] = months.isin([6, 7, 8, 9]).astype(float)
    out["is_inversion_season"] = months.isin([10, 11, 12, 1]).astype(float)
    return out


def _fourier_features(dates: pd.DatetimeIndex, harmonics: int = 2) -> np.ndarray:
    """Generate annual Fourier sin/cos terms for daily seasonality modeling."""
    doy = dates.dayofyear.to_numpy(dtype=float)
    cols: list[np.ndarray] = []
    for k in range(1, harmonics + 1):
        angle = 2.0 * np.pi * k * doy / 365.25
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))
    return np.column_stack(cols)


def _fit_predict_prophet(
    train_df: pd.DataFrame,
    horizon_dates: pd.DatetimeIndex,
    target: str = "AQI",
    freq: str = "D",
) -> pd.DataFrame:
    """Fit Prophet with Indian seasonal regressors and festival holidays."""
    from prophet import Prophet

    low, high = _target_bounds(target)
    ordered = train_df.sort_values("date").copy()
    prophet_train = ordered[["date", "y"]].rename(columns={"date": "ds"})
    prophet_train = _add_indian_seasonal_regressors(prophet_train, date_col="ds")

    min_dt = pd.Timestamp(ordered["date"].min())
    max_dt = pd.Timestamp(horizon_dates.max())
    holidays_df = build_indian_aqi_holidays(min_dt, max_dt) if freq.upper() == "D" else None

    model = Prophet(
        yearly_seasonality=10 if freq.upper() == "D" else True,
        weekly_seasonality=(freq.upper() == "D"),
        daily_seasonality=False,
        holidays=holidays_df,
        seasonality_mode="additive",
        changepoint_prior_scale=0.05,
        interval_width=0.95,
    )
    model.add_regressor("is_monsoon", standardize=False)
    model.add_regressor("is_inversion_season", standardize=False)
    model.fit(prophet_train)

    future = pd.DataFrame({"ds": horizon_dates})
    future = _add_indian_seasonal_regressors(future, date_col="ds")
    pred = model.predict(future)

    return pd.DataFrame(
        {
            "date": pd.to_datetime(pred["ds"]),
            "yhat": np.clip(pred["yhat"].to_numpy(dtype=float), low, high),
            "yhat_lower": np.clip(pred["yhat_lower"].to_numpy(dtype=float), low, high),
            "yhat_upper": np.clip(pred["yhat_upper"].to_numpy(dtype=float), low, high),
        }
    )


def _fit_predict_sarimax(
    train_df: pd.DataFrame,
    horizon_dates: pd.DatetimeIndex,
    target: str = "AQI",
    freq: str = "D",
    adf_info: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Fit ARIMA/SARIMAX using ADF-guided differencing and seasonal terms."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    low, high = _target_bounds(target)
    ordered = train_df.sort_values("date").copy()
    y_train = ordered["y"].to_numpy(dtype=float)
    train_dates = pd.DatetimeIndex(ordered["date"])

    stationarity = adf_info or check_stationarity_adf(y_train)
    d = int(stationarity.get("recommended_d", 1))

    if freq.upper() == "M":
        exog_train = None
        exog_future = None
        if len(y_train) >= 36:
            seasonal_order = (1, 1, 1, 12)
        elif len(y_train) >= 24:
            seasonal_order = (1, 0, 1, 12)
        else:
            seasonal_order = (0, 0, 0, 0)
    else:
        # Daily data: weekly SARIMAX seasonality + annual Fourier harmonics
        exog_train = _fourier_features(train_dates, harmonics=2)
        exog_future = _fourier_features(horizon_dates, harmonics=2)
        seasonal_order = (1, 0, 1, 7) if len(y_train) >= 60 else (0, 0, 0, 0)

    best_fitted = None
    best_aic = float("inf")
    for p, q in ((1, 1), (2, 1)):
        try:
            model = SARIMAX(
                endog=y_train,
                exog=exog_train,
                order=(p, d, q),
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False)
            if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                best_aic = float(fitted.aic)
                best_fitted = fitted
        except Exception as exc:
            logger.debug("SARIMAX(%d,%d,%d)x%s failed: %s", p, d, q, seasonal_order, exc)

    if best_fitted is None:
        raise RuntimeError("SARIMAX failed to fit across candidate orders.")

    fc = best_fitted.get_forecast(steps=len(horizon_dates), exog=exog_future)
    mean = np.asarray(fc.predicted_mean, dtype=float)
    conf = np.asarray(fc.conf_int(alpha=0.05), dtype=float)

    return pd.DataFrame(
        {
            "date": horizon_dates,
            "yhat": np.clip(mean, low, high),
            "yhat_lower": np.clip(conf[:, 0], low, high),
            "yhat_upper": np.clip(conf[:, 1], low, high),
        }
    )


def _build_lag_row(history_values: list[float], target_date: pd.Timestamp) -> np.ndarray:
    """Build single feature vector from historical values and calendar date."""
    n = len(history_values)
    lag_vals = [history_values[-lag] if n >= lag else history_values[0] for lag in LAGS]
    roll_7 = float(np.mean(history_values[-7:]))
    roll_30 = float(np.mean(history_values[-30:]))

    doy = float(target_date.dayofyear)
    dow = float(target_date.dayofweek)
    is_weekend = 1.0 if target_date.dayofweek >= 5 else 0.0
    fourier = [
        np.sin(2.0 * np.pi * 1 * doy / 365.25),
        np.cos(2.0 * np.pi * 1 * doy / 365.25),
        np.sin(2.0 * np.pi * 2 * doy / 365.25),
        np.cos(2.0 * np.pi * 2 * doy / 365.25),
    ]
    return np.array([*lag_vals, roll_7, roll_30, dow, is_weekend, *fourier], dtype=float)


def _fit_predict_ml(
    train_df: pd.DataFrame,
    horizon_dates: pd.DatetimeIndex,
    target: str = "AQI",
    freq: str = "D",
) -> pd.DataFrame:
    """Fit HistGradientBoostingRegressor and forecast recursively with residual intervals."""
    low, high = _target_bounds(target)
    ordered = train_df.sort_values("date").reset_index(drop=True)
    values = ordered["y"].to_numpy(dtype=float).tolist()
    dates = pd.DatetimeIndex(ordered["date"])

    max_lag = max(LAGS) if freq.upper() == "D" else min(6, max(1, len(values) // 4))
    if len(values) <= max_lag + 8:
        raise ValueError("Series too short for lag-based ML forecasting.")

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    for idx in range(max_lag, len(values)):
        x_rows.append(_build_lag_row(values[:idx], dates[idx]))
        y_rows.append(values[idx])

    x_mat = np.vstack(x_rows)
    y_vec = np.asarray(y_rows, dtype=float)

    model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=5,
        min_samples_leaf=10,
        random_state=42,
    )
    model.fit(x_mat, y_vec)

    resid_std = max(float(np.std(y_vec - model.predict(x_mat))), 5.0)
    rolling_history = list(values)
    preds: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []

    for step, dt in enumerate(horizon_dates, start=1):
        feat = _build_lag_row(rolling_history, pd.Timestamp(dt)).reshape(1, -1)
        pred = float(np.clip(model.predict(feat)[0], low, high))
        half_width = 1.96 * resid_std * np.sqrt(1.0 + 0.05 * step)
        preds.append(pred)
        lowers.append(float(np.clip(pred - half_width, low, high)))
        uppers.append(float(np.clip(pred + half_width, low, high)))
        rolling_history.append(pred)

    return pd.DataFrame(
        {
            "date": horizon_dates,
            "yhat": preds,
            "yhat_lower": lowers,
            "yhat_upper": uppers,
        }
    )


MODEL_REGISTRY: dict[str, Callable[..., pd.DataFrame]] = {
    "Prophet": _fit_predict_prophet,
    "SARIMAX": _fit_predict_sarimax,
    "ML_GradientBoosting": _fit_predict_ml,
}


def forecast_city(
    df: pd.DataFrame,
    city: str,
    target: str = "AQI",
    horizon: int = 180,
    test_days: int = 180,
    freq: str = "D",
    models: Sequence[str] = PRIMARY_MODELS,
    preferred_model: str | None = None,
) -> tuple[ForecastResult, pd.DataFrame]:
    """Evaluate models chronologically, pick best by RMSE, and generate forward forecast.

    Args:
        df: Cleaned AQI DataFrame containing ``date``, ``city``, and ``target``.
        city: Target city name.
        target: Target variable to forecast (e.g., ``AQI``, ``PM2.5``).
        horizon: Forward forecast steps (180–365 for daily ``D``; 6–12 for monthly ``M``).
        test_days: Chronological holdout size (days for ``D``, months for ``M``).
            Automatically capped to <= 35% of available history if series is shorter.
        freq: ``D`` for daily or ``M`` for monthly forecasting.
        models: Candidate models to evaluate (defaults to ``("Prophet", "SARIMAX")``).
        preferred_model: Optional model override instead of auto-selecting lowest RMSE.

    Returns:
        Tuple of ``(best_forecast_result, metrics_comparison_df)``.
    """
    series_df = prepare_target_series(df, city=city, target=target, freq=freq)

    # Ensure sufficient training history while honoring 6-12 month holdouts when data allows
    min_train = 60 if freq.upper() == "D" else 18
    max_allowed_test = max(1, len(series_df) - min_train)
    effective_test = min(test_days, max_allowed_test)
    if effective_test < test_days:
        logger.warning(
            "%s (%s): Capped holdout window from %d to %d %s to retain %d training observations.",
            city,
            target,
            test_days,
            effective_test,
            "months" if freq.upper() == "M" else "days",
            len(series_df) - effective_test,
        )

    train_df, test_df = chronological_train_test_split(series_df, effective_test)
    test_dates = pd.DatetimeIndex(test_df["date"])

    adf_info = check_stationarity_adf(train_df["y"])
    logger.info(
        "%s (%s) | ADF stat=%s, p=%s, stationary=%s, d=%s",
        city,
        target,
        adf_info["adf_statistic"],
        adf_info["p_value"],
        adf_info["is_stationary"],
        adf_info["recommended_d"],
    )

    metric_rows: list[dict[str, object]] = []
    backtests: dict[str, pd.DataFrame] = {}

    candidate_models = list(models)
    for model_name in candidate_models:
        runner = MODEL_REGISTRY.get(model_name)
        if runner is None:
            logger.warning("Unknown model '%s'; skipping.", model_name)
            continue
        try:
            kwargs: dict[str, Any] = {"target": target, "freq": freq}
            if model_name == "SARIMAX":
                kwargs["adf_info"] = adf_info
            pred_df = runner(train_df, test_dates, **kwargs)
            metrics = evaluate_predictions(
                test_df["y"].to_numpy(dtype=float),
                pred_df["yhat"].to_numpy(dtype=float),
                target=target,
            )
            pred_df["actual"] = test_df["y"].to_numpy(dtype=float)
            backtests[model_name] = pred_df
            metric_rows.append(
                {
                    "city": city,
                    "target": target,
                    "freq": freq.upper(),
                    "model": model_name,
                    "train_size": len(train_df),
                    "test_size": len(test_df),
                    "adf_p_value": adf_info["p_value"],
                    "is_stationary": adf_info["is_stationary"],
                    **metrics,
                }
            )
            logger.info(
                "%s (%s) | %-19s | RMSE=%.2f | MAE=%.2f | MAPE=%.1f%%",
                city,
                target,
                model_name,
                metrics["rmse"],
                metrics["mae"],
                metrics["mape"],
            )
        except ImportError as exc:
            logger.warning(
                "Skipping %s for %s (%s): dependency unavailable (%s).",
                model_name,
                city,
                target,
                exc,
            )
        except Exception as exc:
            logger.warning("Model %s failed on %s (%s): %s", model_name, city, target, exc)

    # Resilient fallback to ML_GradientBoosting if both Prophet & SARIMAX failed/unavailable
    if not metric_rows and "ML_GradientBoosting" not in candidate_models:
        logger.warning(
            "Primary models unavailable for %s (%s); falling back to ML_GradientBoosting.",
            city,
            target,
        )
        pred_df = _fit_predict_ml(train_df, test_dates, target=target, freq=freq)
        metrics = evaluate_predictions(
            test_df["y"].to_numpy(dtype=float),
            pred_df["yhat"].to_numpy(dtype=float),
            target=target,
        )
        pred_df["actual"] = test_df["y"].to_numpy(dtype=float)
        backtests["ML_GradientBoosting"] = pred_df
        metric_rows.append(
            {
                "city": city,
                "target": target,
                "freq": freq.upper(),
                "model": "ML_GradientBoosting",
                "train_size": len(train_df),
                "test_size": len(test_df),
                "adf_p_value": adf_info["p_value"],
                "is_stationary": adf_info["is_stationary"],
                **metrics,
            }
        )

    if not metric_rows:
        raise RuntimeError(f"All forecasting models failed for city='{city}', target='{target}'.")

    metrics_df = pd.DataFrame(metric_rows).sort_values("rmse").reset_index(drop=True)
    if preferred_model and preferred_model in backtests:
        chosen_model = preferred_model
    else:
        chosen_model = str(metrics_df.iloc[0]["model"])

    metrics_df["is_best"] = metrics_df["model"] == chosen_model

    chosen_row = metrics_df[metrics_df["model"] == chosen_model].iloc[0]
    chosen_metrics = {
        "rmse": float(chosen_row["rmse"]),
        "mae": float(chosen_row["mae"]),
        "mape": float(chosen_row["mape"]),
        "r2": float(chosen_row["r2"]),
        "bucket_accuracy": (
            float(chosen_row["bucket_accuracy"])
            if pd.notna(chosen_row["bucket_accuracy"])
            else np.nan
        ),
    }

    # Refit selected model on full history to generate forward forecast
    last_date = pd.Timestamp(series_df["date"].max())
    if freq.upper() == "M":
        future_dates = pd.date_range(
            last_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
        )
    else:
        future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    full_adf = check_stationarity_adf(series_df["y"])
    refit_kwargs: dict[str, Any] = {"target": target, "freq": freq}
    if chosen_model == "SARIMAX":
        refit_kwargs["adf_info"] = full_adf
    future_pred = MODEL_REGISTRY[chosen_model](series_df, future_dates, **refit_kwargs)

    future_pred["city"] = city
    future_pred["target"] = target
    future_pred["model_name"] = chosen_model
    for col in ("yhat", "yhat_lower", "yhat_upper"):
        future_pred[col] = future_pred[col].round(2)
    future_pred["predicted_bucket"] = (
        [assign_aqi_bucket(v) for v in future_pred["yhat"]] if target == "AQI" else None
    )

    result = ForecastResult(
        city=city,
        target=target,
        model_name=chosen_model,
        metrics=chosen_metrics,
        backtest_df=backtests[chosen_model],
        forecast_df=future_pred[
            [
                "date",
                "city",
                "target",
                "model_name",
                "yhat",
                "yhat_lower",
                "yhat_upper",
                "predicted_bucket",
            ]
        ],
        stationarity=adf_info,
    )
    return result, metrics_df


def plot_city_forecast(
    city_df: pd.DataFrame,
    result: ForecastResult,
    output_dir: Path = OUTPUT_FIGURES_DIR,
    history_days: int = 365,
) -> Path:
    """Save static PNG plot showing recent history, backtest, and 6–12 month forecast."""
    tail = city_df.sort_values("date").tail(history_days)
    target = result.target
    low, high = _target_bounds(target)

    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.plot(tail["date"], tail[target], color="#1f2937", linewidth=1.4, label=f"Observed {target}")
    ax.plot(
        result.backtest_df["date"],
        result.backtest_df["yhat"],
        color="#2563eb",
        linestyle="--",
        linewidth=1.8,
        label=f"{result.model_name} Backtest (RMSE={result.metrics['rmse']:.1f})",
    )
    ax.plot(
        result.forecast_df["date"],
        result.forecast_df["yhat"],
        color="#dc2626",
        linewidth=2.1,
        label=f"{result.model_name} Forecast",
    )
    ax.fill_between(
        result.forecast_df["date"],
        result.forecast_df["yhat_lower"],
        result.forecast_df["yhat_upper"],
        color="#dc2626",
        alpha=0.18,
        label="95% Confidence Interval",
    )

    ax.set_title(
        f"{result.city} {target} Forecast ({result.model_name} | {len(result.forecast_df)} steps)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel(target if target == "AQI" else f"{target} (µg/m³)")
    y_max = max(float(tail[target].max()), float(result.forecast_df["yhat_upper"].max())) * 1.1
    ax.set_ylim(low, min(high, max(100.0, y_max)))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()

    city_slug = result.city.lower().replace(" ", "_")
    target_slug = target.lower().replace(".", "").replace(" ", "_")
    out_path = output_dir / f"forecast_{city_slug}_{target_slug}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def build_forecast_plotly(
    city_df: pd.DataFrame,
    result: ForecastResult,
    history_days: int = 365,
) -> go.Figure:
    """Build interactive Plotly chart for historical values, backtest, and forward forecast."""
    tail = city_df.sort_values("date").tail(history_days)
    target = result.target
    low, high = _target_bounds(target)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=tail["date"],
            y=tail[target],
            mode="lines",
            name=f"Observed {target}",
            line=dict(color="#1f2937", width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.backtest_df["date"],
            y=result.backtest_df["yhat"],
            mode="lines",
            name=f"{result.model_name} Backtest",
            line=dict(color="#2563eb", width=2.0, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.forecast_df["date"],
            y=result.forecast_df["yhat_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.forecast_df["date"],
            y=result.forecast_df["yhat_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(220, 38, 38, 0.18)",
            name="95% Confidence Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.forecast_df["date"],
            y=result.forecast_df["yhat"],
            mode="lines",
            name=f"{result.model_name} Forecast",
            line=dict(color="#dc2626", width=2.4),
        )
    )

    y_max = max(float(tail[target].max()), float(result.forecast_df["yhat_upper"].max())) * 1.1
    fig.update_layout(
        title=f"{result.city} — {target} Backtest & {len(result.forecast_df)}-Step Forecast ({result.model_name})",
        xaxis_title="Date",
        yaxis_title=target,
        yaxis=dict(range=[low, min(high, max(100.0, y_max))]),
        hovermode="x unified",
        template="plotly_white",
        height=460,
    )
    return fig


def run_forecasting(
    processed_path: Path | None = None,
    forecasts_dir: Path = OUTPUT_FORECASTS_DIR,
    figures_dir: Path = OUTPUT_FIGURES_DIR,
    cities: Sequence[str] | None = None,
    targets: Sequence[str] = DEFAULT_TARGETS,
    horizon: int = 180,
    test_days: int = 180,
    freq: str = "D",
    models: Sequence[str] = PRIMARY_MODELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run multi-city, multi-target forecasting and persist tables + diagnostics.

    Args:
        processed_path: Path to ``aqi_cleaned.csv``.
        forecasts_dir: Output directory for forecast CSVs, metrics, and ADF JSON.
        figures_dir: Output directory for forecast PNG plots.
        cities: Optional city subset (defaults to all cities in dataset).
        targets: Target columns to forecast (defaults to ``("AQI", "PM2.5")``).
        horizon: Future horizon (180–365 for ``D``, 6–12 for ``M``).
        test_days: Chronological backtest window (days for ``D``, months for ``M``).
        freq: ``D`` for daily or ``M`` for monthly steps.
        models: Candidate model names (defaults to ``("Prophet", "SARIMAX")``).

    Returns:
        Tuple of ``(combined_forecasts_df, combined_metrics_df)``.
    """
    ensure_project_dirs()
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_processed_data(processed_path or (DATA_PROCESSED_DIR / "aqi_cleaned.csv"))
    target_cities = list(cities) if cities else sorted(df["city"].unique().tolist())
    valid_targets = [t for t in targets if t in df.columns]
    if not valid_targets:
        raise ValueError(f"None of requested targets {targets} exist in dataset.")

    all_forecasts: list[pd.DataFrame] = []
    all_metrics: list[pd.DataFrame] = []
    stationarity_report: dict[str, dict[str, Any]] = {}

    for city in target_cities:
        city_df = df[df["city"] == city]
        if city_df.empty:
            logger.warning("City '%s' not present in dataset; skipping.", city)
            continue
        stationarity_report[city] = {}

        for target in valid_targets:
            logger.info("Forecasting %s (%s) | freq=%s, horizon=%d, test=%d...", city, target, freq, horizon, test_days)
            result, metrics_df = forecast_city(
                df=df,
                city=city,
                target=target,
                horizon=horizon,
                test_days=test_days,
                freq=freq,
                models=models,
            )
            all_forecasts.append(result.forecast_df)
            all_metrics.append(metrics_df)
            stationarity_report[city][target] = result.stationarity

            city_slug = city.lower().replace(" ", "_")
            target_slug = target.lower().replace(".", "").replace(" ", "_")
            out_csv = forecasts_dir / f"forecast_{city_slug}_{target_slug}.csv"
            result.forecast_df.to_csv(out_csv, index=False)

            if target == "AQI":
                result.forecast_df.to_csv(forecasts_dir / f"forecast_{city_slug}.csv", index=False)

            fig_path = plot_city_forecast(city_df, result, output_dir=figures_dir)
            logger.info(
                "Best model for %s (%s): %s (RMSE=%.2f) -> %s | %s",
                city,
                target,
                result.model_name,
                result.metrics["rmse"],
                out_csv,
                fig_path,
            )

    if not all_forecasts:
        raise RuntimeError("No forecasts were generated.")

    forecasts_combined = pd.concat(all_forecasts, ignore_index=True)
    metrics_combined = pd.concat(all_metrics, ignore_index=True)

    aqi_only = forecasts_combined[forecasts_combined["target"] == "AQI"]
    if not aqi_only.empty:
        aqi_only.to_csv(forecasts_dir / "aqi_forecasts.csv", index=False)

    pollutant_only = forecasts_combined[forecasts_combined["target"] != "AQI"]
    if not pollutant_only.empty:
        pollutant_only.to_csv(forecasts_dir / "pollutant_forecasts.csv", index=False)

    forecasts_combined.to_csv(forecasts_dir / "all_forecasts.csv", index=False)
    metrics_combined.to_csv(forecasts_dir / "model_metrics.csv", index=False)
    (forecasts_dir / "stationarity_diagnostics.json").write_text(
        json.dumps(stationarity_report, indent=2), encoding="utf-8"
    )
    logger.info("Saved combined forecast tables and diagnostics -> %s", forecasts_dir)

    return forecasts_combined, metrics_combined


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Forecast Indian city AQI and key pollutants.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_PROCESSED_DIR / "aqi_cleaned.csv",
        help="Path to cleaned AQI CSV",
    )
    parser.add_argument("--cities", nargs="+", default=None, help="Cities to forecast")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Target variables to forecast (e.g., AQI PM2.5)",
    )
    parser.add_argument(
        "--freq",
        choices=["D", "M"],
        default="D",
        help="Forecast frequency: D (daily, 180-365) or M (monthly, 6-12)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=180,
        help="Forward forecast steps (default: 180 days, or use 365 for 12 months)",
    )
    parser.add_argument(
        "--test-days",
        type=int,
        default=180,
        help="Chronological holdout window size (default: 180 days / 6 months)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(PRIMARY_MODELS),
        help="Candidate models (Prophet, SARIMAX, ML_GradientBoosting)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()
    run_forecasting(
        processed_path=args.input,
        cities=args.cities,
        targets=args.targets,
        horizon=args.horizon,
        test_days=args.test_days,
        freq=args.freq,
        models=args.models,
    )
