"""Exploratory Data Analysis (EDA), statistical summaries, and visualizations."""

from __future__ import annotations

import argparse
import calendar
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    AQI_CATEGORIES,
    AQI_CATEGORY_COLORS,
    AQI_CATEGORY_ORDER,
    DATA_PROCESSED_DIR,
    OUTPUT_FIGURES_DIR,
    POLLUTANTS,
    assign_aqi_bucket,
    ensure_project_dirs,
    setup_logging,
)
from src.preprocessing import load_processed_data  # noqa: E402

logger = logging.getLogger(__name__)

SEASON_ORDER = ("Winter", "Summer", "Monsoon", "Post-Monsoon")
CORE_DISTRIBUTION_METRICS = ("PM2.5", "PM10", "NO2", "SO2", "AQI")
CPCB_24H_THRESHOLDS: dict[str, float] = {
    "PM2.5": 60.0,
    "PM10": 100.0,
    "NO2": 80.0,
    "SO2": 80.0,
    "AQI": 200.0,
}


def compute_city_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute city-level descriptive statistics and CPCB exceedance metrics.

    Args:
        df: Cleaned AQI DataFrame.

    Returns:
        Summary DataFrame sorted by descending mean AQI.
    """
    records: list[dict[str, Any]] = []
    for city, grp in df.groupby("city", sort=True):
        aqi = grp["AQI"].dropna()
        dominant = (
            grp["dominant_pollutant"].dropna().mode().iloc[0]
            if "dominant_pollutant" in grp.columns and not grp["dominant_pollutant"].dropna().empty
            else "N/A"
        )
        records.append(
            {
                "city": city,
                "days": int(len(grp)),
                "start_date": grp["date"].min().strftime("%Y-%m-%d"),
                "end_date": grp["date"].max().strftime("%Y-%m-%d"),
                "aqi_mean": round(float(aqi.mean()), 2),
                "aqi_median": round(float(aqi.median()), 2),
                "aqi_std": round(float(aqi.std()), 2),
                "aqi_p95": round(float(aqi.quantile(0.95)), 2),
                "aqi_max": round(float(aqi.max()), 2),
                "pct_good_satisfactory": round(float((aqi <= 100).mean() * 100.0), 2),
                "pct_poor_plus": round(float((aqi > 200).mean() * 100.0), 2),
                "pct_very_poor_plus": round(float((aqi > 300).mean() * 100.0), 2),
                "pct_severe": round(float((aqi > 400).mean() * 100.0), 2),
                "dominant_pollutant_mode": dominant,
            }
        )
    return pd.DataFrame(records).sort_values("aqi_mean", ascending=False).reset_index(drop=True)


def compute_seasonal_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, median, dispersion, and exceedance rates by city and IMD season."""
    summary = (
        df.groupby(["city", "season"], as_index=False)["AQI"]
        .agg(
            mean_aqi="mean",
            median_aqi="median",
            std_aqi="std",
            p90_aqi=lambda s: s.quantile(0.90),
            pct_poor_plus=lambda s: (s > 200).mean() * 100.0,
            days="count",
        )
    )
    for col in ("mean_aqi", "median_aqi", "std_aqi", "p90_aqi", "pct_poor_plus"):
        summary[col] = summary[col].round(2)
    return summary


def compute_monthly_risk_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute city-by-calendar-month AQI statistics for peak-month ranking."""
    work = df.copy()
    if "month" not in work.columns:
        work["month"] = work["date"].dt.month

    summary = (
        work.groupby(["city", "month"], as_index=False)["AQI"]
        .agg(
            mean_aqi="mean",
            median_aqi="median",
            p95_aqi=lambda s: s.quantile(0.95),
            pct_poor_plus=lambda s: (s > 200).mean() * 100.0,
            pct_very_poor_plus=lambda s: (s > 300).mean() * 100.0,
            days="count",
        )
    )
    summary["month_name"] = summary["month"].map(lambda m: calendar.month_abbr[int(m)])
    summary["city_month"] = summary["city"] + " (" + summary["month_name"] + ")"
    for col in ("mean_aqi", "median_aqi", "p95_aqi", "pct_poor_plus", "pct_very_poor_plus"):
        summary[col] = summary[col].round(2)
    return summary.sort_values("mean_aqi", ascending=False).reset_index(drop=True)


def compute_pollutant_correlation(df: pd.DataFrame, city: str | None = None) -> pd.DataFrame:
    """Compute Pearson correlation matrix across pollutants and AQI."""
    sub = df[df["city"] == city] if city else df
    cols = [col for col in (*POLLUTANTS, "AQI") if col in sub.columns]
    return sub[cols].corr().round(3)


def decompose_city_aqi(df: pd.DataFrame, city: str, period: int = 365) -> pd.DataFrame:
    """Decompose a city's AQI series into trend, seasonal, and residual components.

    Uses ``statsmodels.tsa.seasonal.seasonal_decompose`` when available and the
    series has >= ``2 * period`` observations; otherwise falls back to a rolling
    trend + day-of-year seasonal average.
    """
    sub = df[df["city"] == city].sort_values("date").set_index("date")["AQI"].dropna()
    if len(sub) >= 2 * period:
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose

            res = seasonal_decompose(sub, model="additive", period=period, extrapolate_trend="freq")
            return pd.DataFrame(
                {
                    "date": sub.index,
                    "observed": res.observed.values,
                    "trend": res.trend.values,
                    "seasonal": res.seasonal.values,
                    "resid": res.resid.values,
                }
            )
        except Exception as exc:  # pragma: no cover - optional backend fallback
            logger.warning("statsmodels seasonal_decompose failed (%s); using rolling fallback.", exc)

    trend = sub.rolling(30, min_periods=1, center=True).mean()
    detrended = sub - trend
    seasonal = detrended.groupby(sub.index.dayofyear).transform("mean")
    resid = sub - trend - seasonal
    return pd.DataFrame(
        {
            "date": sub.index,
            "observed": sub.values,
            "trend": trend.values,
            "seasonal": seasonal.values,
            "resid": resid.values,
        }
    )


def _longest_high_risk_streak(series: pd.Series, threshold: float = 300.0) -> int:
    """Return longest consecutive-day streak above ``threshold``."""
    exceed = (series > threshold).to_numpy(dtype=bool)
    max_streak = 0
    current = 0
    for flag in exceed:
        if flag:
            current += 1
            if current > max_streak:
                max_streak = current
        else:
            current = 0
    return int(max_streak)


def extract_policy_findings(df: pd.DataFrame) -> dict[str, Any]:
    """Extract structured EDA findings to inform air-quality policy recommendations.

    Args:
        df: Cleaned daily city-level AQI DataFrame.

    Returns:
        Nested dictionary containing:
        - ``overview``: Date span, city counts, monsoon vs. winter contrast.
        - ``high_risk_ranking``: Cities ranked by mean AQI and Poor+ exceedance rates.
        - ``peak_months_by_city``: Top 3 worst months and cleanest trough month per city.
        - ``dominant_pollutants_by_city``: Dominant pollutant shares and mean pollutant levels.
        - ``high_risk_periods``: Festival/winter inversion window (Oct–Jan) vs. monsoon
          (Jun–Sep) stats, top city-month episodes, and consecutive severe-day streaks.
        - ``policy_recommendations_context``: Targeted action signals per city.
    """
    work = df.copy()
    if "month" not in work.columns:
        work["month"] = work["date"].dt.month
    if "year" not in work.columns:
        work["year"] = work["date"].dt.year

    city_summary = compute_city_summary(work)
    monthly_summary = compute_monthly_risk_summary(work)

    # Peak and cleanest months per city
    peak_months_by_city: dict[str, Any] = {}
    for city, grp in monthly_summary.groupby("city", sort=True):
        ordered = grp.sort_values("mean_aqi", ascending=False)
        top3 = ordered.head(3)[["month", "month_name", "mean_aqi", "p95_aqi", "pct_poor_plus"]]
        trough = ordered.tail(1).iloc[0]
        peak_mean = float(ordered.iloc[0]["mean_aqi"])
        trough_mean = max(float(trough["mean_aqi"]), 1.0)
        peak_months_by_city[city] = {
            "top_peak_months": top3.to_dict(orient="records"),
            "cleanest_month": {
                "month": int(trough["month"]),
                "month_name": str(trough["month_name"]),
                "mean_aqi": float(trough["mean_aqi"]),
            },
            "peak_to_monsoon_ratio": round(peak_mean / trough_mean, 2),
        }

    # Dominant pollutants & concentration profile per city
    present_pollutants = [p for p in POLLUTANTS if p in work.columns]
    dominant_pollutants_by_city: dict[str, Any] = {}
    for city, grp in work.groupby("city", sort=True):
        if "dominant_pollutant" in grp.columns and grp["dominant_pollutant"].notna().any():
            shares = (
                grp["dominant_pollutant"]
                .value_counts(normalize=True)
                .mul(100.0)
                .round(2)
                .to_dict()
            )
            primary_pol = next(iter(shares))
        else:
            shares = {}
            primary_pol = "N/A"

        mean_concentrations = {
            pol: round(float(grp[pol].mean()), 2) for pol in present_pollutants
        }
        exceedance_pct = {
            pol: round(float((grp[pol] > thresh).mean() * 100.0), 2)
            for pol, thresh in CPCB_24H_THRESHOLDS.items()
            if pol in grp.columns
        }
        dominant_pollutants_by_city[city] = {
            "primary_dominant_pollutant": primary_pol,
            "dominant_share_pct": shares,
            "mean_concentrations": mean_concentrations,
            "cpcb_24h_exceedance_pct": exceedance_pct,
        }

    # High-risk windows: Post-Monsoon/Festival & Winter Inversion (Oct-Jan) vs Monsoon (Jun-Sep)
    inversion_mask = work["month"].isin([10, 11, 12, 1])
    festival_mask = work["month"].isin([10, 11])
    monsoon_mask = work["month"].isin([6, 7, 8, 9])

    window_comparison_by_city: dict[str, Any] = {}
    policy_context: dict[str, Any] = {}
    for city, grp in work.groupby("city", sort=True):
        ordered_city = grp.sort_values("date")
        inv = grp[grp["month"].isin([10, 11, 12, 1])]["AQI"]
        fest = grp[grp["month"].isin([10, 11])]["AQI"]
        mon = grp[grp["month"].isin([6, 7, 8, 9])]["AQI"]

        inv_mean = round(float(inv.mean()), 2) if not inv.empty else None
        fest_mean = round(float(fest.mean()), 2) if not fest.empty else None
        mon_mean = round(float(mon.mean()), 2) if not mon.empty else None

        window_comparison_by_city[city] = {
            "oct_jan_inversion_mean_aqi": inv_mean,
            "oct_jan_poor_plus_pct": round(float((inv > 200).mean() * 100.0), 2) if not inv.empty else None,
            "oct_nov_festival_mean_aqi": fest_mean,
            "jun_sep_monsoon_mean_aqi": mon_mean,
            "max_consecutive_very_poor_days": _longest_high_risk_streak(ordered_city["AQI"], 300.0),
            "max_consecutive_poor_days": _longest_high_risk_streak(ordered_city["AQI"], 200.0),
        }

        top_months = [m["month_name"] for m in peak_months_by_city[city]["top_peak_months"]]
        primary_pol = dominant_pollutants_by_city[city]["primary_dominant_pollutant"]
        city_row = city_summary[city_summary["city"] == city].iloc[0]
        risk_tier = (
            "Critical"
            if float(city_row["pct_poor_plus"]) >= 40.0
            else "High"
            if float(city_row["pct_poor_plus"]) >= 15.0
            else "Moderate"
        )
        policy_context[city] = {
            "risk_tier": risk_tier,
            "mean_aqi": float(city_row["aqi_mean"]),
            "poor_plus_days_pct": float(city_row["pct_poor_plus"]),
            "primary_pollutant": primary_pol,
            "priority_months": top_months,
            "focus_window": "Oct-Jan (Post-Monsoon / Festival & Winter Inversion)",
        }

    overall_inv_mean = float(work.loc[inversion_mask, "AQI"].mean()) if inversion_mask.any() else 0.0
    overall_mon_mean = float(work.loc[monsoon_mask, "AQI"].mean()) if monsoon_mask.any() else 0.0
    monsoon_reduction_pct = (
        round((1.0 - overall_mon_mean / overall_inv_mean) * 100.0, 2)
        if overall_inv_mean > 0
        else 0.0
    )

    top_episodes = monthly_summary.head(10)[
        ["city", "month_name", "mean_aqi", "p95_aqi", "pct_poor_plus", "pct_very_poor_plus"]
    ].to_dict(orient="records")

    return {
        "overview": {
            "total_city_days": int(len(work)),
            "cities_analyzed": sorted(work["city"].unique().tolist()),
            "date_range": {
                "start": work["date"].min().strftime("%Y-%m-%d"),
                "end": work["date"].max().strftime("%Y-%m-%d"),
            },
            "worst_city_by_mean_aqi": str(city_summary.iloc[0]["city"]),
            "cleanest_city_by_mean_aqi": str(city_summary.iloc[-1]["city"]),
            "overall_oct_jan_mean_aqi": round(overall_inv_mean, 2),
            "overall_oct_nov_festival_mean_aqi": round(
                float(work.loc[festival_mask, "AQI"].mean()), 2
            )
            if festival_mask.any()
            else None,
            "overall_monsoon_mean_aqi": round(overall_mon_mean, 2),
            "monsoon_aqi_drop_vs_winter_pct": monsoon_reduction_pct,
        },
        "high_risk_ranking": city_summary.to_dict(orient="records"),
        "peak_months_by_city": peak_months_by_city,
        "dominant_pollutants_by_city": dominant_pollutants_by_city,
        "high_risk_periods": {
            "top_city_month_episodes": top_episodes,
            "seasonal_window_comparison_by_city": window_comparison_by_city,
        },
        "policy_recommendations_context": policy_context,
    }


# ---------------------------------------------------------------------------
# Static Publication-Ready Matplotlib & Seaborn Figures
# ---------------------------------------------------------------------------

def plot_aqi_timeseries(df: pd.DataFrame, output_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Save multi-year daily/rolling AQI trend lines with monsoon & winter spike shading."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(14, 6.5))

    # CPCB horizontal threshold bands
    for low, high, label, color in AQI_CATEGORIES:
        ax.axhspan(low, high, color=color, alpha=0.06)
        if high <= 400:
            ax.text(
                df["date"].min(),
                high - 12,
                label,
                fontsize=8,
                color="#4b5563",
                alpha=0.8,
                va="top",
            )

    # Highlight annual Jun-Sep monsoon dip and Oct-Jan post-monsoon/winter spike windows
    years = sorted(df["date"].dt.year.unique())
    min_dt, max_dt = df["date"].min(), df["date"].max()
    for yr in years:
        mon_start = max(min_dt, pd.Timestamp(year=yr, month=6, day=1))
        mon_end = min(max_dt, pd.Timestamp(year=yr, month=9, day=30))
        if mon_start < mon_end:
            ax.axvspan(mon_start, mon_end, color="#0ea5e9", alpha=0.07)

        win_start = max(min_dt, pd.Timestamp(year=yr, month=10, day=15))
        win_end = min(max_dt, pd.Timestamp(year=yr + 1, month=1, day=31))
        if win_start < win_end:
            ax.axvspan(win_start, win_end, color="#ef4444", alpha=0.07)

    palette = sns.color_palette("tab10", n_colors=max(1, df["city"].nunique()))
    for idx, (city, grp) in enumerate(df.groupby("city", sort=True)):
        ordered = grp.sort_values("date")
        rolling = ordered["AQI"].rolling(30, min_periods=1).mean()
        ax.plot(
            ordered["date"],
            rolling,
            linewidth=2.1,
            color=palette[idx % len(palette)],
            label=f"{city} (30d MA)",
        )

    handles, labels = ax.get_legend_handles_labels()
    handles.extend(
        [
            Patch(facecolor="#0ea5e9", alpha=0.18, label="Monsoon Dip (Jun–Sep)"),
            Patch(facecolor="#ef4444", alpha=0.18, label="Festival & Winter Inversion (Oct–Jan)"),
        ]
    )
    ax.legend(handles=handles, loc="upper right", ncol=2, frameon=True, fontsize=9)
    ax.set_title(
        "Multi-Year AQI Trends Across Indian Cities (30-Day Rolling Mean)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("CPCB AQI")
    ax.set_ylim(0, min(500, max(360, float(df["AQI"].quantile(0.99)) + 30)))
    fig.tight_layout()

    out_path = output_dir / "aqi_timeseries_by_city.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_seasonal_distribution(df: pd.DataFrame, output_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Save seasonal and monthly AQI boxplots highlighting monsoon dips vs. winter spikes."""
    sns.set_theme(style="whitegrid", context="notebook")
    work = df.copy()
    if "month" not in work.columns:
        work["month"] = work["date"].dt.month

    fig, (ax_season, ax_month) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [1, 1.15]})

    # Panel 1: IMD Seasonal boxplots
    sns.boxplot(
        data=work,
        x="season",
        y="AQI",
        hue="city",
        order=[s for s in SEASON_ORDER if s in work["season"].unique()],
        ax=ax_season,
        showfliers=False,
    )
    ax_season.axhline(200, color="#ea580c", linestyle="--", linewidth=1.1, alpha=0.8, label="Poor Threshold (200)")
    ax_season.set_title("IMD Seasonal AQI Distribution Across Indian Cities", fontsize=13, fontweight="bold")
    ax_season.set_xlabel("IMD Season")
    ax_season.set_ylabel("CPCB AQI")
    ax_season.legend(title="City / Reference", loc="upper right", ncol=2, fontsize=9)

    # Panel 2: Calendar Month boxplots with Monsoon & Festival/Winter window shading
    month_order = list(range(1, 13))
    month_names = [calendar.month_abbr[m] for m in month_order]
    work["month_abbr"] = work["month"].map(lambda m: calendar.month_abbr[int(m)])

    # Zero-indexed month x-coordinates: Jan=0 .. Dec=11
    ax_month.axvspan(-0.5, 0.5, color="#ef4444", alpha=0.09, label="Winter Inversion (Dec–Jan)")
    ax_month.axvspan(10.5, 11.5, color="#ef4444", alpha=0.09)
    ax_month.axvspan(8.5, 10.5, color="#f97316", alpha=0.10, label="Post-Monsoon / Festival Window (Oct–Nov)")
    ax_month.axvspan(4.5, 8.5, color="#0ea5e9", alpha=0.09, label="Monsoon Washout (Jun–Sep)")

    sns.boxplot(
        data=work,
        x="month_abbr",
        y="AQI",
        hue="city",
        order=month_names,
        ax=ax_month,
        showfliers=False,
    )
    ax_month.axhline(200, color="#ea580c", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_month.set_title(
        "Monthly AQI Cycle: Monsoon Washout vs. Festival & Winter Inversion Spikes",
        fontsize=13,
        fontweight="bold",
    )
    ax_month.set_xlabel("Calendar Month")
    ax_month.set_ylabel("CPCB AQI")
    ax_month.legend(loc="upper center", ncol=4, fontsize=8.5, frameon=True)

    fig.tight_layout()
    out_path = output_dir / "aqi_seasonal_distribution.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_pollutant_correlation(df: pd.DataFrame, output_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Save pollutant + AQI Pearson correlation heatmap."""
    sns.set_theme(style="white", context="notebook")
    corr = compute_pollutant_correlation(df)
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pollutant & CPCB AQI Correlation Matrix (All Cities)", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_path = output_dir / "pollutant_correlation_heatmap.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_pollutant_distributions(df: pd.DataFrame, output_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Save distribution plots (KDE + thresholds) for PM2.5, PM10, NO2, SO2, and AQI across cities."""
    sns.set_theme(style="whitegrid", context="notebook")
    metrics = [col for col in CORE_DISTRIBUTION_METRICS if col in df.columns]
    if not metrics:
        raise ValueError("No target pollutant/AQI columns available for distribution plots.")

    n_metrics = len(metrics)
    ncols = 3
    nrows = int(np.ceil(n_metrics / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    palette = sns.color_palette("tab10", n_colors=max(1, df["city"].nunique()))
    cities = sorted(df["city"].unique().tolist())

    for idx, metric in enumerate(metrics):
        ax = axes_flat[idx]
        upper_lim = max(float(df[metric].quantile(0.995)) * 1.1, 1.0)
        for c_idx, city in enumerate(cities):
            vals = df.loc[df["city"] == city, metric].dropna()
            if vals.nunique() < 2:
                continue
            sns.kdeplot(
                vals,
                ax=ax,
                fill=True,
                alpha=0.18,
                linewidth=1.8,
                color=palette[c_idx % len(palette)],
                label=city,
                clip=(0.0, upper_lim),
            )
        threshold = CPCB_24H_THRESHOLDS.get(metric)
        if threshold is not None:
            ax.axvline(
                threshold,
                color="#dc2626",
                linestyle="--",
                linewidth=1.3,
                label=f"CPCB Limit ({threshold:.0f})",
            )
        unit = "CPCB Score" if metric == "AQI" else "µg/m³"
        ax.set_title(f"{metric} Distribution Across Cities", fontsize=11.5, fontweight="bold")
        ax.set_xlabel(f"{metric} ({unit})")
        ax.set_ylabel("Density")
        ax.set_xlim(0.0, upper_lim)
        ax.legend(fontsize=8, loc="upper right")

    for unused_idx in range(n_metrics, len(axes_flat)):
        axes_flat[unused_idx].set_visible(False)

    fig.suptitle(
        "Key Pollutant & AQI Distributions Across Indian Cities",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    out_path = output_dir / "pollutant_distributions.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_high_risk_ranking(df: pd.DataFrame, output_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Save city high-risk ranking & top peak city-month episodes chart."""
    sns.set_theme(style="whitegrid", context="notebook")
    city_summary = compute_city_summary(df).sort_values("pct_poor_plus", ascending=True)
    monthly_top = compute_monthly_risk_summary(df).head(10).iloc[::-1]

    fig, (ax_city, ax_peak) = plt.subplots(1, 2, figsize=(15, 6))

    # Left panel: City ranking by % Poor+ (AQI > 200) and % Very Poor+ (AQI > 300)
    y_pos = np.arange(len(city_summary))
    bars_poor = ax_city.barh(
        y_pos,
        city_summary["pct_poor_plus"],
        color="#f97316",
        alpha=0.85,
        label="Poor+ Days (AQI > 200)",
    )
    ax_city.barh(
        y_pos,
        city_summary["pct_very_poor_plus"],
        color="#991b1b",
        alpha=0.92,
        label="Very Poor / Severe Days (AQI > 300)",
    )
    ax_city.set_yticks(y_pos)
    ax_city.set_yticklabels(city_summary["city"], fontweight="bold")
    ax_city.set_xlabel("Percentage of Days (%)")
    ax_city.set_title("City High-Risk Ranking (% High-Pollution Days)", fontsize=12.5, fontweight="bold")
    max_x = max(20.0, float(city_summary["pct_poor_plus"].max()) * 1.28)
    ax_city.set_xlim(0, max_x)

    for bar, (_, row) in zip(bars_poor, city_summary.iterrows()):
        ax_city.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"Mean {row['aqi_mean']:.0f} | Dom: {row['dominant_pollutant_mode']}",
            va="center",
            fontsize=8.5,
            color="#1f2937",
        )
    ax_city.legend(loc="lower right", fontsize=8.5)

    # Right panel: Worst City-Month peak periods colored by CPCB AQI bucket
    episode_colors = [
        AQI_CATEGORY_COLORS.get(assign_aqi_bucket(val) or "Moderate", "#6b7280")
        for val in monthly_top["mean_aqi"]
    ]
    bars_peak = ax_peak.barh(
        monthly_top["city_month"],
        monthly_top["mean_aqi"],
        color=episode_colors,
        edgecolor="white",
    )
    ax_peak.axvline(200, color="#ea580c", linestyle="--", linewidth=1.1, label="Poor (200)")
    ax_peak.axvline(300, color="#991b1b", linestyle=":", linewidth=1.2, label="Very Poor (300)")
    ax_peak.set_xlabel("Mean Monthly CPCB AQI")
    ax_peak.set_title("Top 10 Peak Pollution City-Month Windows", fontsize=12.5, fontweight="bold")
    ax_peak.set_xlim(0, max(350.0, float(monthly_top["mean_aqi"].max()) * 1.2))

    for bar, (_, row) in zip(bars_peak, monthly_top.iterrows()):
        ax_peak.text(
            bar.get_width() + 4.0,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean_aqi']:.0f} (P95: {row['p95_aqi']:.0f})",
            va="center",
            fontsize=8.5,
            color="#1f2937",
        )
    ax_peak.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out_path = output_dir / "high_risk_city_ranking.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_category_breakdown(df: pd.DataFrame, output_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Save stacked horizontal bar chart of CPCB AQI bucket shares per city."""
    counts = pd.crosstab(df["city"], df["AQI_Bucket"], normalize="index") * 100.0
    ordered_cols = [c for c in AQI_CATEGORY_ORDER if c in counts.columns]
    counts = counts[ordered_cols]

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = [AQI_CATEGORY_COLORS[c] for c in ordered_cols]
    counts.plot(kind="barh", stacked=True, color=colors, ax=ax, edgecolor="white", linewidth=0.5)
    ax.set_title("Share of Days by CPCB AQI Category (%)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Percentage of Days (%)")
    ax.set_ylabel("City")
    ax.set_xlim(0, 100)
    ax.legend(title="AQI Category", bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()

    out_path = output_dir / "aqi_category_breakdown.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_monthly_heatmap(df: pd.DataFrame, output_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Save city x month average AQI heatmap to reveal annual pollution cycles."""
    work = df.copy()
    if "month" not in work.columns:
        work["month"] = work["date"].dt.month
    pivot = (
        work.pivot_table(index="city", columns="month", values="AQI", aggfunc="mean")
        .reindex(columns=range(1, 13))
        .round(1)
    )
    pivot.columns = [calendar.month_abbr[m] for m in range(1, 13)]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5, ax=ax)
    ax.set_title("Mean Monthly CPCB AQI by City", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("City")
    fig.tight_layout()

    out_path = output_dir / "monthly_aqi_heatmap.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Interactive Plotly Figure Builders (shared with dashboard/app.py)
# ---------------------------------------------------------------------------

def build_timeseries_plotly(
    df: pd.DataFrame,
    metric: str = "AQI",
    show_rolling: bool = True,
) -> go.Figure:
    """Build an interactive Plotly time-series chart with optional CPCB bands."""
    fig = go.Figure()
    if metric == "AQI":
        for low, high, label, color in AQI_CATEGORIES:
            fig.add_hrect(
                y0=low,
                y1=high,
                fillcolor=color,
                opacity=0.07,
                line_width=0,
                annotation_text=label if high <= 400 else None,
                annotation_position="top left",
            )

    for city, grp in df.groupby("city", sort=True):
        ordered = grp.sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=ordered["date"],
                y=ordered[metric],
                mode="lines",
                name=f"{city} (Daily)",
                opacity=0.45 if show_rolling else 0.9,
                line=dict(width=1.2 if show_rolling else 2.0),
            )
        )
        if show_rolling and metric in ordered.columns:
            rolling = ordered[metric].rolling(14, min_periods=1).mean()
            fig.add_trace(
                go.Scatter(
                    x=ordered["date"],
                    y=rolling,
                    mode="lines",
                    name=f"{city} (14d MA)",
                    line=dict(width=2.4),
                )
            )

    fig.update_layout(
        title=f"{metric} Over Time",
        xaxis_title="Date",
        yaxis_title=metric,
        hovermode="x unified",
        template="plotly_white",
        height=440,
    )
    return fig


def build_seasonal_plotly(df: pd.DataFrame) -> go.Figure:
    """Build interactive seasonal AQI boxplot."""
    return px.box(
        df,
        x="season",
        y="AQI",
        color="city",
        category_orders={"season": list(SEASON_ORDER)},
        title="Seasonal AQI Distribution (IMD Seasons)",
        template="plotly_white",
        height=420,
    )


def build_category_breakdown_plotly(df: pd.DataFrame) -> go.Figure:
    """Build stacked horizontal bar chart of CPCB category shares."""
    counts = pd.crosstab(df["city"], df["AQI_Bucket"], normalize="index") * 100.0
    ordered_cols = [c for c in AQI_CATEGORY_ORDER if c in counts.columns]
    fig = go.Figure()
    for bucket in ordered_cols:
        fig.add_trace(
            go.Bar(
                y=counts.index,
                x=counts[bucket].round(1),
                name=bucket,
                orientation="h",
                marker_color=AQI_CATEGORY_COLORS[bucket],
            )
        )
    fig.update_layout(
        barmode="stack",
        title="CPCB AQI Category Distribution (%)",
        xaxis_title="Percentage of Days (%)",
        yaxis_title="City",
        template="plotly_white",
        height=380,
    )
    return fig


def build_pollutant_corr_plotly(df: pd.DataFrame, city: str | None = None) -> go.Figure:
    """Build interactive pollutant correlation heatmap."""
    corr = compute_pollutant_correlation(df, city=city)
    title_suffix = f" — {city}" if city else " — All Cities"
    return px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Pollutant & AQI Correlation{title_suffix}",
        template="plotly_white",
        height=440,
    )


def run_eda(
    processed_path: Path | None = None,
    figures_dir: Path = OUTPUT_FIGURES_DIR,
) -> dict[str, Any]:
    """Run full exploratory analysis, save tables/PNGs, and return policy findings.

    Args:
        processed_path: Path to ``aqi_cleaned.csv``.
        figures_dir: Output directory for generated PNG charts and JSON/CSV summaries.

    Returns:
        Structured dictionary containing ``city_summary``, ``seasonal_summary``,
        ``monthly_summary``, ``figures``, and ``key_findings`` (peak months,
        dominant pollutants per city, high-risk periods, and policy context).
    """
    ensure_project_dirs()
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_processed_data(processed_path or (DATA_PROCESSED_DIR / "aqi_cleaned.csv"))
    logger.info("Running EDA on %d rows across %d cities.", len(df), df["city"].nunique())

    city_summary = compute_city_summary(df)
    seasonal_summary = compute_seasonal_summary(df)
    monthly_summary = compute_monthly_risk_summary(df)
    key_findings = extract_policy_findings(df)

    city_summary.to_csv(figures_dir / "city_summary.csv", index=False)
    seasonal_summary.to_csv(figures_dir / "seasonal_summary.csv", index=False)
    monthly_summary.to_csv(figures_dir / "monthly_risk_summary.csv", index=False)
    (figures_dir / "eda_summary.json").write_text(
        json.dumps(key_findings, indent=2), encoding="utf-8"
    )

    generated_figures = [
        plot_aqi_timeseries(df, figures_dir),
        plot_seasonal_distribution(df, figures_dir),
        plot_pollutant_correlation(df, figures_dir),
        plot_pollutant_distributions(df, figures_dir),
        plot_high_risk_ranking(df, figures_dir),
        plot_category_breakdown(df, figures_dir),
        plot_monthly_heatmap(df, figures_dir),
    ]
    for fig_path in generated_figures:
        logger.info("Generated figure -> %s", fig_path)

    return {
        "city_summary": city_summary,
        "seasonal_summary": seasonal_summary,
        "monthly_summary": monthly_summary,
        "key_findings": key_findings,
        "figures": [str(p) for p in generated_figures],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA and generate figures for Indian AQI data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_PROCESSED_DIR / "aqi_cleaned.csv",
        help="Path to cleaned AQI CSV",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=OUTPUT_FIGURES_DIR,
        help="Output directory for figures and summaries",
    )
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    args = _parse_args()
    eda_output = run_eda(processed_path=args.input, figures_dir=args.figures_dir)
    logger.info(
        "EDA complete. Worst city: %s | Monsoon AQI drop vs Oct–Jan: %.1f%%",
        eda_output["key_findings"]["overview"]["worst_city_by_mean_aqi"],
        eda_output["key_findings"]["overview"]["monsoon_aqi_drop_vs_winter_pct"],
    )
