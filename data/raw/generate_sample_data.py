"""Fallback synthetic CPCB-style AQI dataset generator for Indian cities.

Generates realistic daily pollutant concentrations (PM2.5, PM10, NO2, SO2, CO,
O3, NH3) and CPCB NAQI scores for major Indian cities when no real CPCB CSV or
JSON dataset is present in ``data/raw/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# Allow running both as `python data/raw/generate_sample_data.py` and via import
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CITY_PROFILES,
    DATA_RAW_DIR,
    DEFAULT_CITIES,
    CityProfile,
    assign_aqi_bucket,
    compute_cpcb_aqi,
    ensure_project_dirs,
    setup_logging,
)

logger = logging.getLogger(__name__)


def _simulate_city_series(
    profile: CityProfile,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    missing_rate: float = 0.03,
) -> pd.DataFrame:
    """Simulate realistic daily pollutant series for a single Indian city."""
    n = len(dates)
    day_of_year = dates.dayofyear.to_numpy(dtype=float)
    day_of_week = dates.dayofweek.to_numpy(dtype=int)

    # Seasonal wave peaking in late December / early January, lowest in monsoon (Jul-Aug)
    winter_factor = np.cos(2.0 * np.pi * (day_of_year - 5.0) / 365.25)
    # Strong monsoon washout attenuation centered around July-August (doy ~215)
    monsoon_dip = 1.0 - 0.48 * np.exp(-0.5 * ((day_of_year - 215.0) / 35.0) ** 2)
    # Post-monsoon stubble burning & festive spike around late Oct - mid Nov (doy ~308)
    post_monsoon_spike = np.exp(-0.5 * ((day_of_year - 308.0) / 14.0) ** 2)
    if profile.city == "Delhi":
        spike_amp = 95.0
    elif profile.city == "Kolkata":
        spike_amp = 32.0
    else:
        spike_amp = 12.0

    # Autocorrelated synoptic weather noise (AR(1))
    ar_noise = np.zeros(n, dtype=float)
    eps = rng.normal(0.0, 1.0, size=n)
    for i in range(1, n):
        ar_noise[i] = 0.72 * ar_noise[i - 1] + 0.69 * eps[i]

    # Mild weekday traffic boost (+6% Mon-Fri vs Sun)
    traffic_factor = np.where(day_of_week < 5, 1.04, 0.92)
    # Subtle multi-year trend
    trend = np.linspace(1.03, 0.97, n)

    pm25 = (
        (profile.pm25_base + profile.pm25_winter_amp * np.maximum(-0.35, winter_factor))
        * monsoon_dip
        * traffic_factor
        * trend
        + spike_amp * post_monsoon_spike
        + ar_noise * (0.22 * profile.pm25_base)
    )
    pm25 = np.clip(pm25, 6.0, 480.0)

    # Coarse PM10 correlates strongly with PM2.5 + summer dust (Mar-May, doy ~125)
    summer_dust = 1.0 + 0.30 * np.exp(-0.5 * ((day_of_year - 125.0) / 32.0) ** 2)
    pm10 = pm25 * profile.pm10_ratio * summer_dust + rng.normal(0.0, 14.0, size=n)
    pm10 = np.clip(pm10, pm25 + 4.0, 650.0)

    no2 = (
        profile.no2_base
        * (1.0 + 0.25 * winter_factor)
        * monsoon_dip
        * np.where(day_of_week < 5, 1.08, 0.86)
        + ar_noise * 6.5
        + rng.normal(0.0, 4.0, size=n)
    )
    no2 = np.clip(no2, 4.0, 220.0)

    so2 = (
        profile.so2_base * (1.0 + 0.18 * winter_factor) * monsoon_dip
        + rng.normal(0.0, 2.5, size=n)
    )
    so2 = np.clip(so2, 2.0, 120.0)

    co = (
        profile.co_base * (1.0 + 0.28 * winter_factor) * monsoon_dip * traffic_factor
        + ar_noise * 0.18
        + rng.normal(0.0, 0.12, size=n)
    )
    co = np.clip(co, 0.15, 8.0)

    # Ozone peaks in sunny pre-monsoon/summer months
    o3_seasonal = 1.0 + 0.35 * np.exp(-0.5 * ((day_of_year - 130.0) / 45.0) ** 2)
    o3 = profile.o3_base * o3_seasonal * monsoon_dip + rng.normal(0.0, 6.0, size=n)
    o3 = np.clip(o3, 5.0, 190.0)

    nh3 = (
        profile.nh3_base * (1.0 + 0.20 * winter_factor) * monsoon_dip
        + rng.normal(0.0, 4.0, size=n)
    )
    nh3 = np.clip(nh3, 3.0, 160.0)

    df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "City": profile.city,
            "State": profile.state,
            "StationId": profile.station_id,
            "StationName": profile.station_name,
            "PM2.5": np.round(pm25, 2),
            "PM10": np.round(pm10, 2),
            "NO2": np.round(no2, 2),
            "SO2": np.round(so2, 2),
            "CO": np.round(co, 2),
            "O3": np.round(o3, 2),
            "NH3": np.round(nh3, 2),
        }
    )

    # Inject realistic sparse sensor missingness
    pollutant_cols = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]
    if missing_rate > 0:
        for col in pollutant_cols:
            mask = rng.random(n) < missing_rate
            df.loc[mask, col] = np.nan

    # Compute CPCB AQI & AQI_Bucket
    aqi_values: list[float | None] = []
    buckets: list[str | None] = []
    for row in df[pollutant_cols].to_dict(orient="records"):
        aqi, _ = compute_cpcb_aqi(row)
        aqi_values.append(aqi)
        buckets.append(assign_aqi_bucket(aqi))

    df["AQI"] = aqi_values
    df["AQI_Bucket"] = buckets
    return df


def generate_synthetic_aqi_dataset(
    output_csv: Path | None = None,
    cities: Sequence[str] = DEFAULT_CITIES,
    start_date: str = "2021-01-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
    write_station_metadata: bool = True,
) -> Path:
    """Generate a fallback CPCB-formatted CSV dataset and station metadata JSON.

    Args:
        output_csv: Destination CSV path. Defaults to
            ``data/raw/cpcb_indian_cities_sample.csv``.
        cities: Sequence of city names from ``CITY_PROFILES``.
        start_date: Inclusive start date (YYYY-MM-DD).
        end_date: Inclusive end date (YYYY-MM-DD).
        seed: Random seed for reproducible generation.
        write_station_metadata: Whether to also write ``stations_metadata.json``
            into ``data/raw/``.

    Returns:
        Path to the generated CSV file.
    """
    ensure_project_dirs()
    destination = output_csv or (DATA_RAW_DIR / "cpcb_indian_cities_sample.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    rng = np.random.default_rng(seed)

    frames: list[pd.DataFrame] = []
    metadata_records: list[dict[str, object]] = []

    for city in cities:
        profile = CITY_PROFILES.get(city)
        if profile is None:
            logger.warning("City '%s' not found in CITY_PROFILES; skipping.", city)
            continue
        logger.info("Generating synthetic CPCB records for %s (%d days)...", city, len(dates))
        frames.append(_simulate_city_series(profile, dates, rng))
        metadata_records.append(
            {
                "city": profile.city,
                "state": profile.state,
                "station_id": profile.station_id,
                "station_name": profile.station_name,
                "latitude": profile.latitude,
                "longitude": profile.longitude,
                "climate_zone": profile.climate_zone,
            }
        )

    if not frames:
        raise ValueError("No valid cities selected for synthetic AQI generation.")

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(destination, index=False)
    logger.info("Saved fallback sample AQI CSV (%d rows) -> %s", len(combined), destination)

    if write_station_metadata:
        meta_path = destination.parent / "stations_metadata.json"
        meta_path.write_text(json.dumps(metadata_records, indent=2), encoding="utf-8")
        logger.info("Saved CPCB station metadata -> %s", meta_path)

    return destination


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fallback CPCB-style AQI dataset for Indian cities."
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=list(DEFAULT_CITIES),
        help="List of cities to simulate (available: " + ", ".join(CITY_PROFILES) + ")",
    )
    parser.add_argument("--start-date", default="2021-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default="2025-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_RAW_DIR / "cpcb_indian_cities_sample.csv",
        help="Output CSV file path",
    )
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()
    generate_synthetic_aqi_dataset(
        output_csv=args.output,
        cities=args.cities,
        start_date=args.start_date,
        end_date=args.end_date,
        seed=args.seed,
    )
