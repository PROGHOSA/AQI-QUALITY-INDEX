"""Shared configuration, CPCB NAQI breakpoints, station metadata, and logging helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

# Directory paths anchored to repository root
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Final[Path] = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Final[Path] = PROJECT_ROOT / "data" / "processed"
OUTPUT_FIGURES_DIR: Final[Path] = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_FORECASTS_DIR: Final[Path] = PROJECT_ROOT / "outputs" / "forecasts"

# Standard CPCB monitored pollutants
POLLUTANTS: Final[tuple[str, ...]] = (
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "O3",
    "NH3",
)

# Physical upper bounds for outlier clipping (in standard units: ug/m3, CO in mg/m3)
POLLUTANT_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "PM2.5": (0.0, 1000.0),
    "PM10": (0.0, 1500.0),
    "NO2": (0.0, 500.0),
    "SO2": (0.0, 400.0),
    "CO": (0.0, 50.0),
    "O3": (0.0, 400.0),
    "NH3": (0.0, 500.0),
    "AQI": (0.0, 500.0),
}

# Official CPCB National Air Quality Index (NAQI) breakpoint tables:
# Each tuple is (conc_low, conc_high, aqi_low, aqi_high).
# Units: ug/m3 for PM2.5, PM10, NO2, SO2, O3, NH3; mg/m3 for CO.
CPCB_BREAKPOINTS: Final[dict[str, tuple[tuple[float, float, int, int], ...]]] = {
    "PM2.5": (
        (0.0, 30.0, 0, 50),
        (30.0, 60.0, 51, 100),
        (60.0, 90.0, 101, 200),
        (90.0, 120.0, 201, 300),
        (120.0, 250.0, 301, 400),
        (250.0, 500.0, 401, 500),
    ),
    "PM10": (
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 250.0, 101, 200),
        (250.0, 350.0, 201, 300),
        (350.0, 430.0, 301, 400),
        (430.0, 1000.0, 401, 500),
    ),
    "NO2": (
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 180.0, 101, 200),
        (180.0, 280.0, 201, 300),
        (280.0, 400.0, 301, 400),
        (400.0, 800.0, 401, 500),
    ),
    "SO2": (
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 380.0, 101, 200),
        (380.0, 800.0, 201, 300),
        (800.0, 1600.0, 301, 400),
        (1600.0, 2400.0, 401, 500),
    ),
    "CO": (
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 50.0, 401, 500),
    ),
    "O3": (
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 168.0, 101, 200),
        (168.0, 208.0, 201, 300),
        (208.0, 748.0, 301, 400),
        (748.0, 1000.0, 401, 500),
    ),
    "NH3": (
        (0.0, 200.0, 0, 50),
        (200.0, 400.0, 51, 100),
        (400.0, 800.0, 101, 200),
        (800.0, 1200.0, 201, 300),
        (1200.0, 1800.0, 301, 400),
        (1800.0, 2400.0, 401, 500),
    ),
}

# CPCB AQI categories: (lower_inclusive, upper_inclusive, label, hex_color)
AQI_CATEGORIES: Final[tuple[tuple[float, float, str, str], ...]] = (
    (0.0, 50.0, "Good", "#009966"),
    (50.0, 100.0, "Satisfactory", "#58B957"),
    (100.0, 200.0, "Moderate", "#FFDE33"),
    (200.0, 300.0, "Poor", "#FF9933"),
    (300.0, 400.0, "Very Poor", "#CC0033"),
    (400.0, 500.0, "Severe", "#7E0023"),
)

AQI_CATEGORY_ORDER: Final[tuple[str, ...]] = tuple(cat[2] for cat in AQI_CATEGORIES)
AQI_CATEGORY_COLORS: Final[dict[str, str]] = {cat[2]: cat[3] for cat in AQI_CATEGORIES}


@dataclass(frozen=True)
class CityProfile:
    """Metadata and climatological profile for an Indian CPCB city/station."""

    city: str
    state: str
    station_id: str
    station_name: str
    latitude: float
    longitude: float
    climate_zone: str
    pm25_base: float
    pm25_winter_amp: float
    pm10_ratio: float
    no2_base: float
    so2_base: float
    co_base: float
    o3_base: float
    nh3_base: float


# Primary cities + expandable CPCB station catalog
CITY_PROFILES: Final[dict[str, CityProfile]] = {
    "Delhi": CityProfile(
        city="Delhi",
        state="Delhi",
        station_id="DL001",
        station_name="Anand Vihar, Delhi - DPCC",
        latitude=28.6469,
        longitude=77.3160,
        climate_zone="Indo-Gangetic Plain",
        pm25_base=98.0,
        pm25_winter_amp=95.0,
        pm10_ratio=2.05,
        no2_base=52.0,
        so2_base=16.0,
        co_base=1.65,
        o3_base=44.0,
        nh3_base=38.0,
    ),
    "Mumbai": CityProfile(
        city="Mumbai",
        state="Maharashtra",
        station_id="MH001",
        station_name="Bandra Kurla Complex, Mumbai - MPCB",
        latitude=19.0653,
        longitude=72.8681,
        climate_zone="Coastal West",
        pm25_base=44.0,
        pm25_winter_amp=28.0,
        pm10_ratio=2.15,
        no2_base=36.0,
        so2_base=14.0,
        co_base=1.05,
        o3_base=35.0,
        nh3_base=22.0,
    ),
    "Kolkata": CityProfile(
        city="Kolkata",
        state="West Bengal",
        station_id="WB001",
        station_name="Ballygunge, Kolkata - WBPCB",
        latitude=22.5368,
        longitude=88.3638,
        climate_zone="Lower Gangetic Delta",
        pm25_base=66.0,
        pm25_winter_amp=58.0,
        pm10_ratio=1.95,
        no2_base=42.0,
        so2_base=15.0,
        co_base=1.25,
        o3_base=38.0,
        nh3_base=26.0,
    ),
    "Bengaluru": CityProfile(
        city="Bengaluru",
        state="Karnataka",
        station_id="KA001",
        station_name="BTM Layout, Bengaluru - KSPCB",
        latitude=12.9166,
        longitude=77.6101,
        climate_zone="Deccan Plateau",
        pm25_base=34.0,
        pm25_winter_amp=16.0,
        pm10_ratio=2.10,
        no2_base=34.0,
        so2_base=9.0,
        co_base=0.95,
        o3_base=36.0,
        nh3_base=18.0,
    ),
    # Additional expandable CPCB cities (used on demand via CLI or custom config)
    "Chennai": CityProfile(
        city="Chennai",
        state="Tamil Nadu",
        station_id="TN001",
        station_name="Alandur Bus Depot, Chennai - CPCB",
        latitude=12.9971,
        longitude=80.1915,
        climate_zone="Coastal South-East",
        pm25_base=36.0,
        pm25_winter_amp=14.0,
        pm10_ratio=1.90,
        no2_base=26.0,
        so2_base=11.0,
        co_base=0.88,
        o3_base=34.0,
        nh3_base=20.0,
    ),
    "Hyderabad": CityProfile(
        city="Hyderabad",
        state="Telangana",
        station_id="TS001",
        station_name="Sanathnagar, Hyderabad - TSPCB",
        latitude=17.4563,
        longitude=78.4426,
        climate_zone="Deccan Plateau",
        pm25_base=42.0,
        pm25_winter_amp=22.0,
        pm10_ratio=2.05,
        no2_base=32.0,
        so2_base=12.0,
        co_base=0.98,
        o3_base=39.0,
        nh3_base=21.0,
    ),
}

DEFAULT_CITIES: Final[tuple[str, ...]] = ("Delhi", "Mumbai", "Kolkata", "Bengaluru")


def ensure_project_dirs() -> None:
    """Create required data and output directories if they do not exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        OUTPUT_FIGURES_DIR,
        OUTPUT_FORECASTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with a consistent timestamped format.

    Args:
        level: Standard Python logging level (e.g., ``logging.INFO``).

    Returns:
        Root logger configured for the project.
    """
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(level)
    return root_logger


def get_imd_season(month: int) -> str:
    """Map calendar month (1-12) to India Meteorological Department (IMD) season.

    Args:
        month: Calendar month number from 1 to 12.

    Returns:
        IMD season name: ``Winter``, ``Summer``, ``Monsoon``, or ``Post-Monsoon``.
    """
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def assign_aqi_bucket(aqi_value: float | None) -> str | None:
    """Return the official CPCB AQI category label for a numeric AQI value.

    Args:
        aqi_value: Composite CPCB AQI score (0-500).

    Returns:
        CPCB category string or ``None`` if input is missing/NaN.
    """
    if aqi_value is None:
        return None
    try:
        val = float(aqi_value)
    except (TypeError, ValueError):
        return None
    if val != val:  # NaN check without requiring math/numpy import at call site
        return None

    clamped = max(0.0, min(500.0, val))
    for low, high, label, _ in AQI_CATEGORIES:
        if low <= clamped <= high:
            return label
    return "Severe"


def compute_sub_index(pollutant: str, concentration: float | None) -> float | None:
    """Compute the official CPCB NAQI linear sub-index for a single pollutant.

    Args:
        pollutant: Pollutant name (e.g., ``PM2.5``, ``PM10``, ``NO2``).
        concentration: Observed concentration in standard CPCB units.

    Returns:
        Sub-index on the 0-500 scale, or ``None`` if invalid/missing.
    """
    if concentration is None:
        return None
    try:
        conc = float(concentration)
    except (TypeError, ValueError):
        return None
    if conc != conc or conc < 0.0:
        return None

    table = CPCB_BREAKPOINTS.get(pollutant)
    if not table:
        return None

    for bp_low, bp_high, i_low, i_high in table:
        if conc <= bp_high:
            if bp_high == bp_low:
                return float(i_high)
            return i_low + ((conc - bp_low) / (bp_high - bp_low)) * (i_high - i_low)
    return 500.0


def compute_cpcb_aqi(
    concentrations: dict[str, float | None],
) -> tuple[float | None, str | None]:
    """Compute composite CPCB AQI and dominant pollutant from a row of concentrations.

    Per CPCB NAQI rules, at least 3 pollutants must be valid, including at least
    one of ``PM2.5`` or ``PM10``.

    Args:
        concentrations: Mapping from pollutant name to numeric concentration.

    Returns:
        Tuple of ``(aqi_value, dominant_pollutant)``.
    """
    sub_indices: dict[str, float] = {}
    for pol, val in concentrations.items():
        sub = compute_sub_index(pol, val)
        if sub is not None:
            sub_indices[pol] = sub

    has_particulate = "PM2.5" in sub_indices or "PM10" in sub_indices
    if len(sub_indices) < 3 or not has_particulate:
        return None, None

    dominant = max(sub_indices, key=lambda key: sub_indices[key])
    aqi = round(min(500.0, sub_indices[dominant]), 1)
    return aqi, dominant

