"""End-to-end CLI pipeline runner for Indian Cities AQI Analysis & Forecasting."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_CITIES,
    OUTPUT_FIGURES_DIR,
    OUTPUT_FORECASTS_DIR,
    setup_logging,
)
from src.eda import run_eda  # noqa: E402
from src.forecasting import DEFAULT_TARGETS, PRIMARY_MODELS, run_forecasting  # noqa: E402
from src.preprocessing import run_preprocessing  # noqa: E402

logger = logging.getLogger(__name__)


def _resolve_freq_and_test_window(
    horizon: int,
    freq: str,
    test_periods: int | None,
) -> tuple[str, int]:
    """Resolve effective frequency (``M`` vs ``D``) and chronological holdout length."""
    if freq == "auto":
        effective_freq = "M" if horizon <= 24 else "D"
    else:
        effective_freq = freq

    if test_periods is not None:
        return effective_freq, test_periods

    if effective_freq == "M":
        return effective_freq, min(max(horizon, 6), 12)
    return effective_freq, 180


def run_pipeline(
    cities: list[str] | None = None,
    targets: list[str] | None = None,
    horizon: int = 12,
    freq: str = "auto",
    test_periods: int | None = None,
    models: list[str] | None = None,
    allow_fallback: bool = True,
    skip_preprocessing: bool = False,
    skip_eda: bool = False,
    skip_forecasting: bool = False,
) -> dict[str, object]:
    """Execute preprocessing, EDA, and forecasting in sequence.

    Args:
        cities: Cities to include (defaults to ``DEFAULT_CITIES``).
        targets: Target variables to forecast (defaults to ``["AQI", "PM2.5"]``).
        horizon: Forecast steps (6–12 for monthly ``M`` or 180–365 for daily ``D``).
        freq: ``"auto"``, ``"M"``, or ``"D"``.
        test_periods: Chronological holdout size; inferred automatically if ``None``.
        models: Candidate forecasting models (defaults to ``["Prophet", "SARIMAX"]``).
        allow_fallback: Generate synthetic CPCB fallback data if ``data/raw/`` is empty.
        skip_preprocessing: Skip Step 1 and reuse existing ``aqi_cleaned.csv``.
        skip_eda: Skip Step 2 (EDA charts and policy summary).
        skip_forecasting: Skip Step 3 (model training and forecasts).

    Returns:
        Summary dictionary with outputs from each executed stage.
    """
    pipeline_start = time.perf_counter()
    selected_cities = cities or list(DEFAULT_CITIES)
    selected_targets = targets or list(DEFAULT_TARGETS)
    selected_models = models or list(PRIMARY_MODELS)
    effective_freq, effective_test = _resolve_freq_and_test_window(horizon, freq, test_periods)

    cleaned_path = DATA_PROCESSED_DIR / "aqi_cleaned.csv"
    results: dict[str, object] = {
        "cities": selected_cities,
        "freq": effective_freq,
        "horizon": horizon,
        "test_periods": effective_test,
    }

    if not skip_preprocessing:
        logger.info("=== [1/3] Running Preprocessing (cities=%s) ===", selected_cities)
        cleaned_df = run_preprocessing(
            raw_dir=DATA_RAW_DIR,
            output_path=cleaned_path,
            cities=selected_cities,
            allow_fallback=allow_fallback,
            print_summary=True,
        )
        results["cleaned_rows"] = int(len(cleaned_df))
    else:
        logger.info("=== [1/3] Skipping Preprocessing (using %s) ===", cleaned_path)

    if not skip_eda:
        logger.info("=== [2/3] Running Exploratory Data Analysis (EDA) ===")
        eda_out = run_eda(processed_path=cleaned_path, figures_dir=OUTPUT_FIGURES_DIR)
        results["eda_figures"] = eda_out["figures"]
        results["key_findings"] = eda_out["key_findings"]
    else:
        logger.info("=== [2/3] Skipping EDA ===")

    if not skip_forecasting:
        logger.info(
            "=== [3/3] Running Forecasting (targets=%s, freq=%s, horizon=%d, test=%d) ===",
            selected_targets,
            effective_freq,
            horizon,
            effective_test,
        )
        forecasts_df, metrics_df = run_forecasting(
            processed_path=cleaned_path,
            forecasts_dir=OUTPUT_FORECASTS_DIR,
            figures_dir=OUTPUT_FIGURES_DIR,
            cities=selected_cities,
            targets=selected_targets,
            horizon=horizon,
            test_days=effective_test,
            freq=effective_freq,
            models=selected_models,
        )
        results["forecast_rows"] = int(len(forecasts_df))
        results["metrics_rows"] = int(len(metrics_df))
    else:
        logger.info("=== [3/3] Skipping Forecasting ===")

    elapsed = time.perf_counter() - pipeline_start
    logger.info("Pipeline completed successfully in %.2f seconds.", elapsed)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end AQI Preprocessing, EDA, and Forecasting pipeline."
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=list(DEFAULT_CITIES),
        help="Indian cities to process and forecast (default: Delhi Mumbai Kolkata Bengaluru)",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Target metrics to forecast (default: AQI PM2.5)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=12,
        help="Forecast horizon: 6-12 (months when freq=M/auto) or 180-365 (days when freq=D)",
    )
    parser.add_argument(
        "--freq",
        choices=["auto", "M", "D"],
        default="auto",
        help="Series frequency: auto (M if horizon<=24 else D), M (monthly), or D (daily)",
    )
    parser.add_argument(
        "--test-periods",
        type=int,
        default=None,
        help="Chronological test holdout length (default: 6-12 for M, 180 for D)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(PRIMARY_MODELS),
        help="Forecasting models to compare (default: Prophet SARIMAX)",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail if data/raw/ contains no CSV/JSON files instead of generating sample data",
    )
    parser.add_argument("--skip-preprocessing", action="store_true", help="Skip preprocessing step")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA step")
    parser.add_argument("--skip-forecasting", action="store_true", help="Skip forecasting step")
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()
    run_pipeline(
        cities=args.cities,
        targets=args.targets,
        horizon=args.horizon,
        freq=args.freq,
        test_periods=args.test_periods,
        models=args.models,
        allow_fallback=not args.no_fallback,
        skip_preprocessing=args.skip_preprocessing,
        skip_eda=args.skip_eda,
        skip_forecasting=args.skip_forecasting,
    )
