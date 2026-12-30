"""Data ingestion, cleaning, outlier detection, imputation, and CPCB AQI preprocessing."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    POLLUTANT_BOUNDS,
    POLLUTANTS,
    assign_aqi_bucket,
    compute_cpcb_aqi,
    ensure_project_dirs,
    get_imd_season,
    setup_logging,
)

logger = logging.getLogger(__name__)

# Flexible column aliases for CPCB CAAQMS exports & public Kaggle AQI datasets
COLUMN_ALIASES: dict[str, str] = {
    "date": "date",
    "datetime": "date",
    "timestamp": "date",
    "last_update": "date",
    "from_date": "date",
    "sampling_date": "date",
    "city": "city",
    "city_name": "city",
    "state": "state",
    "station": "station_name",
    "stationname": "station_name",
    "station_name": "station_name",
    "location": "station_name",
    "stationid": "station_id",
    "station_id": "station_id",
    "pm2.5": "PM2.5",
    "pm2_5": "PM2.5",
    "pm25": "PM2.5",
    "pm10": "PM10",
    "pm_10": "PM10",
    "no2": "NO2",
    "so2": "SO2",
    "co": "CO",
    "o3": "O3",
    "ozone": "O3",
    "nh3": "NH3",
    "aqi": "AQI",
    "aqi_calculated": "AQI",
    "aqi_bucket": "AQI_Bucket",
}

CITY_NAME_CANONICAL: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
}

IGNORED_RAW_FILENAMES = {"stations_metadata.json"}

# Conservative lower domain floors below which statistical checks will not flag values,
# preserving legitimate high-pollution Indian winter episodes when medians are moderate.
STATISTICAL_CHECK_FLOORS: dict[str, float] = {
    "PM2.5": 250.0,
    "PM10": 400.0,
    "NO2": 150.0,
    "SO2": 80.0,
    "CO": 5.0,
    "O3": 150.0,
    "NH3": 100.0,
    "AQI": 350.0,
}


def discover_raw_files(raw_dir: Path = DATA_RAW_DIR) -> list[Path]:
    """Find all raw CPCB CSV and JSON measurement files in ``raw_dir``.

    Args:
        raw_dir: Directory containing raw AQI files.

    Returns:
        Sorted list of discovered CSV/JSON paths.
    """
    if not raw_dir.exists():
        return []
    return [
        path
        for path in sorted(raw_dir.iterdir())
        if path.is_file()
        and path.suffix.lower() in {".csv", ".json"}
        and path.name.lower() not in IGNORED_RAW_FILENAMES
    ]


def _read_single_raw_file(path: Path) -> pd.DataFrame:
    """Load a CSV or JSON AQI file into a raw DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict):
            for key in ("records", "data", "results", "items"):
                if isinstance(payload.get(key), list):
                    return pd.DataFrame(payload[key])
            return pd.DataFrame([payload])
        raise ValueError(f"Unsupported JSON structure in {path}")

    raise ValueError(f"Unsupported raw file extension: {path.suffix}")


def _standardize_city_name(value: object) -> str:
    """Normalize city names (e.g., Bangalore -> Bengaluru)."""
    text = str(value).strip()
    return CITY_NAME_CANONICAL.get(text.lower(), text)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, standardize city/station labels, and coerce numeric columns.

    Args:
        df: Raw input DataFrame from CPCB CSV/JSON sources.

    Returns:
        DataFrame with canonical column names (``date``, ``city``, ``station``,
        pollutants, ``AQI``) and numeric measurement types.
    """
    renamed: dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]

    out = df.rename(columns=renamed).copy()
    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated(keep="first")]

    if "date" not in out.columns:
        raise KeyError("Raw dataset must contain a 'Date' / 'Datetime' / 'Timestamp' column.")

    if "city" not in out.columns:
        if "station_name" in out.columns:
            logger.warning("No 'city' column found; deriving city from 'station_name'.")
            out["city"] = out["station_name"].astype(str).str.split(",").str[-1].str.strip()
        else:
            raise KeyError("Raw dataset must contain a 'City' or 'Station' column.")

    out["city"] = out["city"].where(out["city"].notna(), "").map(_standardize_city_name)
    out = out[out["city"] != ""].copy()

    # Derive a consistent canonical `station` identifier for station-level cleaning
    if "station_name" in out.columns and out["station_name"].notna().any():
        station_series = out["station_name"].astype(str).str.strip()
        if "station_id" in out.columns:
            station_series = station_series.where(
                out["station_name"].notna() & (station_series != ""),
                out["station_id"].astype(str).str.strip(),
            )
    elif "station_id" in out.columns and out["station_id"].notna().any():
        station_series = out["station_id"].astype(str).str.strip()
    else:
        station_series = out["city"] + " - City Aggregate"

    out["station"] = station_series.where(
        station_series.ne("") & station_series.ne("nan"),
        out["city"] + " - Default Station",
    )

    numeric_cols = [col for col in (*POLLUTANTS, "AQI") if col in out.columns]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def parse_dates_and_deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Parse timestamps into a consistent DatetimeIndex and resolve duplicate station-date rows.

    Sub-daily timestamps or duplicate rows sharing the same ``(city, station, date)``
    are aggregated by taking the mean of numeric readings and preserving first
    non-null metadata.

    Args:
        df: Column-normalized AQI DataFrame.

    Returns:
        Tuple of ``(deduplicated_df_with_datetime_index, duplicate_records_merged)``.
    """
    work = df.copy()
    parsed_dates = pd.to_datetime(work["date"], errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(parsed_dates):
        parsed_dates = pd.to_datetime(work["date"], errors="coerce", utc=True).dt.tz_localize(None)
    invalid_date_count = int(parsed_dates.isna().sum())
    if invalid_date_count > 0:
        logger.warning("Dropping %d rows with unparseable date/timestamp values.", invalid_date_count)

    work["date"] = parsed_dates
    work = work.dropna(subset=["date", "city", "station"]).copy()
    # Normalize to timezone-naive daily timestamps
    if getattr(work["date"].dt, "tz", None) is not None:
        work["date"] = work["date"].dt.tz_localize(None)
    work["date"] = work["date"].dt.normalize()

    total_rows = len(work)
    numeric_cols = [col for col in (*POLLUTANTS, "AQI") if col in work.columns]
    agg_spec: dict[str, str] = {col: "mean" for col in numeric_cols}
    for meta_col in ("state", "station_id", "station_name", "source_file"):
        if meta_col in work.columns:
            agg_spec[meta_col] = "first"

    deduped = (
        work.groupby(["city", "station", "date"], as_index=False)
        .agg(agg_spec)
        .sort_values(["city", "station", "date"])
        .reset_index(drop=True)
    )
    duplicates_merged = total_rows - len(deduped)
    if duplicates_merged > 0:
        logger.info("Merged %d duplicate (city, station, date) records.", duplicates_merged)

    deduped = deduped.set_index("date", drop=False)
    deduped.index.name = "timestamp"
    return deduped, duplicates_merged


def clean_outliers_and_invalid(
    df: pd.DataFrame,
    iqr_multiplier: float = 4.0,
    mad_z_threshold: float = 6.5,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Detect and nullify invalid/negative readings and extreme statistical outliers.

    Combines:
    1. Domain-aware sensor bounds from ``POLLUTANT_BOUNDS`` (e.g., negatives,
       ``AQI > 500``, ``PM2.5 > 1000``).
    2. Per-city robust statistical screening (Tukey upper IQR fence AND modified
       MAD Z-score above ``STATISTICAL_CHECK_FLOORS``) to catch telemetry spikes
       without removing genuine severe winter pollution episodes.

    Args:
        df: Deduplicated AQI DataFrame.
        iqr_multiplier: Multiplier on IQR for the upper fence ``Q3 + k * IQR``.
        mad_z_threshold: Modified Z-score threshold using Median Absolute Deviation.

    Returns:
        Tuple of ``(cleaned_df, cleaned_count_per_column)``.
    """
    cleaned = df.reset_index(drop=True).copy()
    measurement_cols = [col for col in (*POLLUTANTS, "AQI") if col in cleaned.columns]
    outlier_counts: dict[str, int] = {}

    for col in measurement_cols:
        low, high = POLLUTANT_BOUNDS[col]
        series = cleaned[col].astype(float)

        # Stage 1: Domain-aware physical bounds
        domain_invalid = series.notna() & ((series < low) | (series > high))
        stat_invalid = pd.Series(False, index=cleaned.index)

        # Stage 2: Per-city statistical outlier detection
        floor_val = STATISTICAL_CHECK_FLOORS.get(col, high * 0.5)
        for city_name in cleaned["city"].unique():
            city_mask = cleaned["city"] == city_name
            city_vals = series.loc[city_mask].dropna()
            city_valid = city_vals[(city_vals >= low) & (city_vals <= high)]
            if len(city_valid) < 30:
                continue

            q1 = float(city_valid.quantile(0.25))
            q3 = float(city_valid.quantile(0.75))
            iqr = q3 - q1
            upper_fence = q3 + iqr_multiplier * iqr if iqr > 0 else high

            median = float(city_valid.median())
            mad = float((city_valid - median).abs().median())
            if mad > 1e-6:
                mod_z = 0.6745 * (series.loc[city_mask] - median) / mad
            else:
                mod_z = pd.Series(0.0, index=cleaned.index[city_mask])

            flagged = (
                series.loc[city_mask].notna()
                & (series.loc[city_mask] > floor_val)
                & (series.loc[city_mask] > upper_fence)
                & (mod_z > mad_z_threshold)
            )
            stat_invalid.loc[city_mask] = flagged

        total_invalid = domain_invalid | stat_invalid
        count = int(total_invalid.sum())
        outlier_counts[col] = count
        if count > 0:
            logger.info(
                "Cleaned %d invalid/outlier readings in '%s' (domain=%d, statistical=%d).",
                count,
                col,
                int(domain_invalid.sum()),
                int((stat_invalid & ~domain_invalid).sum()),
            )
            cleaned.loc[total_invalid, col] = np.nan

    cleaned = cleaned.set_index("date", drop=False)
    cleaned.index.name = "timestamp"
    return cleaned, outlier_counts


def impute_missing_values(df: pd.DataFrame, interp_limit: int = 7) -> pd.DataFrame:
    """Impute missing readings via time-aware interpolation and station/city seasonal medians.

    Imputation hierarchy for each numeric column:
    1. Reindex each ``(city, station)`` onto a continuous daily ``DatetimeIndex``.
    2. Time-aware interpolation (``method="time"``) up to ``interp_limit`` days.
    3. ``(station, season)`` median.
    4. ``(city, season)`` median.
    5. ``city`` overall median, then dataset median fallback.

    Args:
        df: Outlier-cleaned station-date DataFrame.
        interp_limit: Maximum consecutive missing days filled by time interpolation.

    Returns:
        Continuous daily station-level DataFrame with imputed pollutant/AQI values.
    """
    measurement_cols = [col for col in (*POLLUTANTS, "AQI") if col in df.columns]
    station_frames: list[pd.DataFrame] = []

    for (city_name, station_name), grp in df.groupby(["city", "station"], sort=True):
        ordered = grp.sort_values("date").copy()
        full_dates = pd.date_range(ordered["date"].min(), ordered["date"].max(), freq="D")
        reindexed = ordered.set_index("date").reindex(full_dates)
        reindexed.index.name = "timestamp"
        reindexed["date"] = reindexed.index
        reindexed["city"] = city_name
        reindexed["station"] = station_name

        for meta_col in ("state", "station_id", "station_name"):
            if meta_col in reindexed.columns:
                reindexed[meta_col] = reindexed[meta_col].ffill().bfill()

        for col in measurement_cols:
            reindexed[col] = (
                reindexed[col]
                .astype(float)
                .interpolate(method="time", limit=interp_limit, limit_direction="both")
            )

        station_frames.append(reindexed.reset_index(drop=True))

    imputed = pd.concat(station_frames, ignore_index=True)
    imputed["month"] = imputed["date"].dt.month
    imputed["season"] = imputed["month"].map(get_imd_season)

    # Hierarchical seasonal median fallbacks: (station, season) -> (city, season) -> city -> global
    for col in measurement_cols:
        if imputed[col].isna().any():
            station_season_med = imputed.groupby(["station", "season"])[col].transform("median")
            imputed[col] = imputed[col].fillna(station_season_med)
        if imputed[col].isna().any():
            city_season_med = imputed.groupby(["city", "season"])[col].transform("median")
            imputed[col] = imputed[col].fillna(city_season_med)
        if imputed[col].isna().any():
            city_med = imputed.groupby("city")[col].transform("median")
            imputed[col] = imputed[col].fillna(city_med)
        if imputed[col].isna().any():
            imputed[col] = imputed[col].fillna(imputed[col].median())
        imputed[col] = imputed[col].round(2)

    imputed = imputed.set_index("date", drop=False)
    imputed.index.name = "timestamp"
    return imputed


def compute_daily_city_aggregates(station_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate station-level data to daily city series with CPCB AQI labels and features.

    Args:
        station_df: Cleaned and imputed station-date DataFrame.

    Returns:
        Daily city-level DataFrame with CPCB ``AQI``, ``AQI_Bucket``,
        ``dominant_pollutant``, calendar/IMD season columns, and lag/rolling features.
    """
    present_pollutants = [col for col in POLLUTANTS if col in station_df.columns]
    numeric_cols = [*present_pollutants, *(["AQI"] if "AQI" in station_df.columns else [])]

    agg_spec: dict[str, str] = {col: "mean" for col in numeric_cols}
    agg_spec["station"] = "nunique"
    if "state" in station_df.columns:
        agg_spec["state"] = "first"

    daily = (
        station_df.reset_index(drop=True)
        .groupby(["city", "date"], as_index=False)
        .agg(agg_spec)
        .rename(columns={"station": "station_count"})
        .sort_values(["city", "date"])
        .reset_index(drop=True)
    )

    for col in present_pollutants:
        daily[col] = daily[col].round(2)

    computed_aqi: list[float | None] = []
    dominant_pollutants: list[str | None] = []
    existing_aqi = daily["AQI"].tolist() if "AQI" in daily.columns else [None] * len(daily)

    for idx, row in enumerate(daily[present_pollutants].to_dict(orient="records")):
        calc_aqi, dominant = compute_cpcb_aqi(row)
        dominant_pollutants.append(dominant)
        raw_val = existing_aqi[idx]
        if raw_val is not None and pd.notna(raw_val):
            computed_aqi.append(round(float(np.clip(raw_val, 0.0, 500.0)), 1))
        else:
            computed_aqi.append(calc_aqi)

    daily["AQI"] = computed_aqi
    daily["dominant_pollutant"] = dominant_pollutants
    daily["AQI_Bucket"] = [assign_aqi_bucket(val) for val in daily["AQI"]]

    # Calendar & IMD seasonal attributes
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)
    daily["season"] = daily["month"].map(get_imd_season)

    # Per-city time-series lag & rolling features
    grouped_aqi = daily.groupby("city")["AQI"]
    for lag in (1, 7, 14, 30):
        daily[f"aqi_lag_{lag}"] = grouped_aqi.shift(lag)
    daily["aqi_roll_mean_7"] = grouped_aqi.transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    ).round(2)
    daily["aqi_roll_mean_30"] = grouped_aqi.transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    ).round(2)
    daily["aqi_roll_std_7"] = (
        grouped_aqi.transform(lambda s: s.rolling(7, min_periods=1).std()).fillna(0.0).round(2)
    )

    daily = daily.set_index("date", drop=False)
    daily.index.name = "timestamp"
    return daily


def compute_monthly_city_aggregates(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly city-level AQI and pollutant aggregates with CPCB bucket labels.

    Args:
        daily_df: Daily city-level cleaned DataFrame.

    Returns:
        Monthly city-level summary DataFrame.
    """
    work = daily_df.reset_index(drop=True).copy()
    work["year_month"] = work["date"].dt.to_period("M").dt.to_timestamp()
    present_pollutants = [col for col in POLLUTANTS if col in work.columns]

    rows: list[dict[str, Any]] = []
    for (city, ym), grp in work.groupby(["city", "year_month"], sort=True):
        aqi_vals = grp["AQI"].dropna()
        mean_aqi = round(float(aqi_vals.mean()), 1) if not aqi_vals.empty else None
        dom_mode = (
            grp["dominant_pollutant"].dropna().mode().iloc[0]
            if "dominant_pollutant" in grp.columns and not grp["dominant_pollutant"].dropna().empty
            else None
        )
        record: dict[str, Any] = {
            "city": city,
            "month_start": ym.strftime("%Y-%m-%d"),
            "year": int(ym.year),
            "month": int(ym.month),
            "season": get_imd_season(int(ym.month)),
            "days_count": int(len(grp)),
            "aqi_mean": mean_aqi,
            "aqi_median": round(float(aqi_vals.median()), 1) if not aqi_vals.empty else None,
            "aqi_max": round(float(aqi_vals.max()), 1) if not aqi_vals.empty else None,
            "poor_plus_days": int((aqi_vals > 200).sum()),
            "severe_days": int((aqi_vals > 400).sum()),
            "dominant_pollutant": dom_mode,
            "AQI_Bucket": assign_aqi_bucket(mean_aqi),
        }
        for pol in present_pollutants:
            record[pol] = round(float(grp[pol].mean()), 2)
        rows.append(record)

    return pd.DataFrame(rows).sort_values(["city", "month_start"]).reset_index(drop=True)


def _compute_missingness(df: pd.DataFrame, cols: Sequence[str]) -> dict[str, dict[str, float | int]]:
    """Compute missing count and percentage for each target column."""
    total = max(len(df), 1)
    report: dict[str, dict[str, float | int]] = {}
    for col in cols:
        if col not in df.columns:
            continue
        missing = int(df[col].isna().sum())
        report[col] = {
            "missing_count": missing,
            "missing_pct": round(missing / total * 100.0, 2),
        }
    return report


def build_data_quality_summary(
    raw_df: pd.DataFrame,
    deduped_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    duplicates_merged: int,
    outlier_counts: dict[str, int],
) -> dict[str, Any]:
    """Build a structured data quality summary across preprocessing stages."""
    cols = [col for col in (*POLLUTANTS, "AQI") if col in raw_df.columns or col in daily_df.columns]
    cities = sorted(daily_df["city"].unique().tolist())
    stations_by_city = (
        deduped_df.groupby("city")["station"].unique().apply(lambda arr: sorted(arr.tolist())).to_dict()
    )
    min_dt = daily_df["date"].min()
    max_dt = daily_df["date"].max()

    return {
        "raw_rows": int(len(raw_df)),
        "station_date_rows": int(len(deduped_df)),
        "duplicates_merged": int(duplicates_merged),
        "cleaned_daily_city_rows": int(len(daily_df)),
        "cleaned_monthly_city_rows": int(len(monthly_df)),
        "date_range": {
            "start": min_dt.strftime("%Y-%m-%d"),
            "end": max_dt.strftime("%Y-%m-%d"),
            "calendar_days": int((max_dt - min_dt).days + 1),
        },
        "cities_count": len(cities),
        "cities": cities,
        "stations_count": int(deduped_df["station"].nunique()),
        "stations_by_city": stations_by_city,
        "outliers_cleaned": outlier_counts,
        "missingness_before": _compute_missingness(raw_df, cols),
        "missingness_after": _compute_missingness(daily_df, cols),
    }


def print_data_quality_summary(summary: dict[str, Any]) -> None:
    """Print a human-readable data quality summary report to stdout."""
    dr = summary["date_range"]
    lines = [
        "=" * 72,
        "CPCB AQI PREPROCESSING — DATA QUALITY SUMMARY",
        "=" * 72,
        f"Raw records loaded          : {summary['raw_rows']:,}",
        f"Duplicates merged           : {summary['duplicates_merged']:,}",
        f"Unique station-date rows    : {summary['station_date_rows']:,}",
        f"Cleaned daily city rows     : {summary['cleaned_daily_city_rows']:,}",
        f"Cleaned monthly city rows   : {summary['cleaned_monthly_city_rows']:,}",
        f"Date range                  : {dr['start']} to {dr['end']} ({dr['calendar_days']:,} days)",
        f"Cities covered ({summary['cities_count']})          : {', '.join(summary['cities'])}",
        f"Stations covered ({summary['stations_count']})        :",
    ]
    for city, stations in summary["stations_by_city"].items():
        lines.append(f"  - {city}: {', '.join(stations)}")

    lines.append("-" * 72)
    lines.append(f"{'Column':<10} | {'Missing Before':>18} | {'Outliers Cleaned':>16} | {'Missing After':>16}")
    lines.append("-" * 72)
    before = summary["missingness_before"]
    after = summary["missingness_after"]
    outliers = summary["outliers_cleaned"]
    for col in sorted(set(before) | set(after)):
        b_info = before.get(col, {"missing_count": 0, "missing_pct": 0.0})
        a_info = after.get(col, {"missing_count": 0, "missing_pct": 0.0})
        out_cnt = outliers.get(col, 0)
        b_str = f"{b_info['missing_count']} ({b_info['missing_pct']:.2f}%)"
        a_str = f"{a_info['missing_count']} ({a_info['missing_pct']:.2f}%)"
        lines.append(f"{col:<10} | {b_str:>18} | {out_cnt:>16} | {a_str:>16}")
    lines.append("=" * 72)
    print("\n".join(lines))


def load_raw_aqi_data(
    raw_dir: Path = DATA_RAW_DIR,
    allow_fallback: bool = True,
    cities_filter: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load and combine raw AQI CSV/JSON files, generating fallback data if needed.

    Args:
        raw_dir: Directory containing raw AQI files.
        allow_fallback: When True and no CSV/JSON measurement files exist in
            ``raw_dir``, generates a synthetic CPCB-style fallback dataset.
        cities_filter: Optional subset of cities to keep.

    Returns:
        Combined DataFrame with standardized column names.
    """
    ensure_project_dirs()
    files = discover_raw_files(raw_dir)

    if not files:
        if not allow_fallback:
            raise FileNotFoundError(
                f"No CSV or JSON AQI datasets found in {raw_dir} and allow_fallback=False."
            )
        logger.warning(
            "No local CSV/JSON AQI dataset found in %s. Generating synthetic fallback dataset.",
            raw_dir,
        )
        from data.raw.generate_sample_data import generate_synthetic_aqi_dataset

        generated_path = generate_synthetic_aqi_dataset(
            output_csv=raw_dir / "cpcb_indian_cities_sample.csv"
        )
        files = [generated_path]

    frames: list[pd.DataFrame] = []
    for file_path in files:
        logger.info("Reading raw dataset: %s", file_path)
        raw_df = _read_single_raw_file(file_path)
        if raw_df.empty:
            logger.warning("Skipping empty dataset: %s", file_path)
            continue
        norm_df = normalize_columns(raw_df)
        norm_df["source_file"] = file_path.name
        frames.append(norm_df)

    if not frames:
        raise ValueError(f"All discovered raw files in {raw_dir} were empty.")

    combined = pd.concat(frames, ignore_index=True)
    if cities_filter:
        allowed = {_standardize_city_name(c) for c in cities_filter}
        combined = combined[combined["city"].isin(allowed)].copy()

    return combined


def run_preprocessing(
    raw_dir: Path = DATA_RAW_DIR,
    output_path: Path | None = None,
    cities: Sequence[str] | None = None,
    allow_fallback: bool = True,
    print_summary: bool = True,
) -> pd.DataFrame:
    """Execute the full preprocessing pipeline and save cleaned outputs.

    Args:
        raw_dir: Directory containing raw CPCB CSV/JSON datasets.
        output_path: Destination CSV path. Defaults to
            ``data/processed/aqi_cleaned.csv``.
        cities: Optional city filter list.
        allow_fallback: Generate synthetic sample data if ``raw_dir`` has no CSV/JSON.
        print_summary: Print formatted data quality summary to stdout.

    Returns:
        Cleaned daily city-level DataFrame (with ``DatetimeIndex``).
    """
    ensure_project_dirs()
    destination = output_path or (DATA_PROCESSED_DIR / "aqi_cleaned.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_aqi_data(
        raw_dir=raw_dir,
        allow_fallback=allow_fallback,
        cities_filter=cities,
    )
    logger.info("Loaded %d raw rows across %d city/cities.", len(raw_df), raw_df["city"].nunique())

    deduped_df, duplicates_merged = parse_dates_and_deduplicate(raw_df)
    outlier_cleaned_df, outlier_counts = clean_outliers_and_invalid(deduped_df)
    station_imputed_df = impute_missing_values(outlier_cleaned_df)
    daily_city_df = compute_daily_city_aggregates(station_imputed_df)
    monthly_city_df = compute_monthly_city_aggregates(daily_city_df)

    # Save primary daily city dataset, monthly aggregates, and quality report
    daily_city_df.to_csv(destination, index=False)
    monthly_path = destination.parent / "aqi_monthly_city.csv"
    monthly_city_df.to_csv(monthly_path, index=False)

    summary = build_data_quality_summary(
        raw_df=raw_df,
        deduped_df=deduped_df,
        daily_df=daily_city_df,
        monthly_df=monthly_city_df,
        duplicates_merged=duplicates_merged,
        outlier_counts=outlier_counts,
    )
    summary_path = destination.parent / "data_quality_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "Saved cleaned daily dataset (%d rows) -> %s | monthly aggregates -> %s",
        len(daily_city_df),
        destination,
        monthly_path,
    )
    if print_summary:
        print_data_quality_summary(summary)

    return daily_city_df


def load_processed_data(
    processed_path: Path | None = None,
    auto_run: bool = True,
) -> pd.DataFrame:
    """Load processed AQI CSV, optionally running preprocessing if missing."""
    path = processed_path or (DATA_PROCESSED_DIR / "aqi_cleaned.csv")
    if not path.exists():
        if not auto_run:
            raise FileNotFoundError(f"Processed dataset not found: {path}")
        logger.info("Processed dataset not found at %s; running preprocessing...", path)
        return run_preprocessing(output_path=path)

    df = pd.read_csv(path, parse_dates=["date"])
    df = df.set_index("date", drop=False)
    df.index.name = "timestamp"
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess Indian CPCB AQI datasets.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR, help="Raw data directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_PROCESSED_DIR / "aqi_cleaned.csv",
        help="Cleaned output CSV path",
    )
    parser.add_argument("--cities", nargs="+", default=None, help="Optional cities to include")
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable synthetic fallback dataset generation when data/raw is empty",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress printed data quality summary",
    )
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()
    run_preprocessing(
        raw_dir=args.raw_dir,
        output_path=args.output,
        cities=args.cities,
        allow_fallback=not args.no_fallback,
        print_summary=not args.quiet,
    )
