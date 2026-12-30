"""Interactive Streamlit dashboard for Indian Cities AQI Analysis & Forecasting."""

from __future__ import annotations

import calendar
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    AQI_CATEGORY_COLORS,
    CITY_PROFILES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    OUTPUT_FORECASTS_DIR,
    POLLUTANTS,
    assign_aqi_bucket,
    setup_logging,
)
from src.eda import (  # noqa: E402
    build_category_breakdown_plotly,
    build_pollutant_corr_plotly,
    build_seasonal_plotly,
    build_timeseries_plotly,
    compute_city_summary,
)
from src.forecasting import (  # noqa: E402
    SUPPORTED_MODELS,
    ForecastResult,
    build_forecast_plotly,
    forecast_city,
)
from src.preprocessing import load_processed_data, run_preprocessing  # noqa: E402

setup_logging()
logger = logging.getLogger(__name__)

HORIZON_OPTIONS: dict[str, int] = {
    "6 Months (180 Days)": 180,
    "12 Months (365 Days)": 365,
}

st.set_page_config(
    page_title="Indian Cities AQI Analysis & Forecasting",
    page_icon="🌫️",
    layout="wide",
)


@st.cache_data(show_spinner="Loading cleaned AQI dataset...")
def _get_data() -> pd.DataFrame:
    """Load processed daily AQI dataset from ``data/processed/aqi_cleaned.csv``."""
    return load_processed_data(DATA_PROCESSED_DIR / "aqi_cleaned.csv", auto_run=True)


@st.cache_data(show_spinner=False)
def _load_station_metadata() -> dict[str, dict[str, Any]]:
    """Load station metadata JSON if available, falling back to ``CITY_PROFILES``."""
    meta_map: dict[str, dict[str, Any]] = {
        city: {
            "station_id": prof.station_id,
            "station_name": prof.station_name,
            "state": prof.state,
            "climate_zone": prof.climate_zone,
        }
        for city, prof in CITY_PROFILES.items()
    }
    meta_path = DATA_RAW_DIR / "stations_metadata.json"
    if meta_path.exists():
        try:
            records = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(records, list):
                for rec in records:
                    city = str(rec.get("city", "")).strip()
                    if city:
                        meta_map[city] = rec
        except Exception as exc:
            logger.warning("Could not parse stations_metadata.json: %s", exc)
    return meta_map


@st.cache_data(show_spinner=False)
def _load_saved_forecasts() -> pd.DataFrame | None:
    """Load precomputed forecast table from ``outputs/forecasts/`` if available."""
    for filename in ("all_forecasts.csv", "aqi_forecasts.csv"):
        path = OUTPUT_FORECASTS_DIR / filename
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            if "target" not in df.columns:
                df["target"] = "AQI"
            return df
    return None


@st.cache_data(show_spinner=False)
def _load_saved_metrics() -> pd.DataFrame | None:
    """Load precomputed model comparison metrics from ``outputs/forecasts/model_metrics.csv``."""
    path = OUTPUT_FORECASTS_DIR / "model_metrics.csv"
    if path.exists():
        df = pd.read_csv(path)
        if "target" not in df.columns:
            df["target"] = "AQI"
        return df
    return None


def _render_aqi_badge(aqi_val: float) -> str:
    """Render an HTML pill badge colored by official CPCB AQI category."""
    bucket = assign_aqi_bucket(aqi_val) or "Unknown"
    color = AQI_CATEGORY_COLORS.get(bucket, "#6b7280")
    return (
        f"<span style='background-color:{color};color:white;padding:3px 10px;"
        f"border-radius:12px;font-weight:600;font-size:0.85rem;'>{bucket}</span>"
    )


def _build_saved_forecast_plotly(
    city_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    city: str,
    target: str,
    model_name: str,
    history_days: int = 365,
) -> go.Figure:
    """Build Plotly chart from saved historical and precomputed forecast CSVs."""
    tail = city_df.sort_values("date").tail(history_days)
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
            x=forecast_df["date"],
            y=forecast_df["yhat_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["yhat_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(220, 38, 38, 0.18)",
            name="95% Confidence Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["yhat"],
            mode="lines",
            name=f"{model_name} Forecast",
            line=dict(color="#dc2626", width=2.4),
        )
    )
    fig.update_layout(
        title=f"{city} — {target} {len(forecast_df)}-Day Forecast ({model_name})",
        xaxis_title="Date",
        yaxis_title=target,
        hovermode="x unified",
        template="plotly_white",
        height=460,
    )
    return fig


def _build_monthly_cycle_plotly(df: pd.DataFrame, metric: str = "AQI") -> go.Figure:
    """Build interactive monthly boxplot comparing monsoon dips vs. winter peaks."""
    work = df.copy()
    work["month_num"] = work["date"].dt.month
    work["month_name"] = work["month_num"].map(lambda m: calendar.month_abbr[int(m)])
    month_order = [calendar.month_abbr[m] for m in range(1, 13)]
    fig = px.box(
        work,
        x="month_name",
        y=metric,
        color="city",
        category_orders={"month_name": month_order},
        title=f"Monthly {metric} Cycle (Monsoon Washout vs. Winter Inversion)",
        template="plotly_white",
        height=430,
    )
    if metric == "AQI":
        fig.add_hline(y=200, line_dash="dash", line_color="#ea580c", annotation_text="Poor (200)")
    return fig


def _generate_policy_recommendations(
    city: str,
    city_df: pd.DataFrame,
    forecast_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Build city- and projection-specific policy & public health recommendations."""
    hist_mean = float(city_df["AQI"].mean())
    hist_peak = float(city_df["AQI"].max())
    poor_pct = float((city_df["AQI"] > 200).mean() * 100.0)
    dom_pol = (
        str(city_df["dominant_pollutant"].dropna().mode().iloc[0])
        if "dominant_pollutant" in city_df.columns and not city_df["dominant_pollutant"].dropna().empty
        else "PM2.5"
    )

    if forecast_df is not None and not forecast_df.empty:
        aqi_fc = forecast_df[forecast_df["target"] == "AQI"] if "target" in forecast_df.columns else forecast_df
        if not aqi_fc.empty:
            proj_mean = float(aqi_fc["yhat"].mean())
            proj_peak = float(aqi_fc["yhat"].max())
            proj_poor_pct = float((aqi_fc["yhat"] > 200).mean() * 100.0)
            peak_row = aqi_fc.loc[aqi_fc["yhat"].idxmax()]
            proj_peak_month = pd.Timestamp(peak_row["date"]).strftime("%b %Y")
        else:
            proj_mean, proj_peak, proj_poor_pct, proj_peak_month = hist_mean, hist_peak, poor_pct, "Oct–Jan"
    else:
        proj_mean, proj_peak, proj_poor_pct, proj_peak_month = hist_mean, hist_peak, poor_pct, "Oct–Jan"

    effective_severity = max(hist_mean, proj_mean)
    if effective_severity > 200 or proj_peak > 300 or proj_poor_pct >= 35.0:
        severity_tier = "Critical (Emergency / GRAP Stage III–IV)"
        tier_color = "#CC0033"
    elif effective_severity > 120 or proj_peak > 200 or proj_poor_pct >= 10.0:
        severity_tier = "High (Targeted Mitigation / GRAP Stage I–II)"
        tier_color = "#FF9933"
    else:
        severity_tier = "Moderate (Preventive & Sustained Control)"
        tier_color = "#58B957"

    # Historical peak months
    work = city_df.copy()
    work["month_abbr"] = work["date"].dt.month.map(lambda m: calendar.month_abbr[int(m)])
    top_months = (
        work.groupby("month_abbr")["AQI"].mean().sort_values(ascending=False).head(3).index.tolist()
    )

    vehicle_actions = [
        "Strictly enforce automated **PUCC (Pollution Under Control Certificate)** checks at fuel stations and ANPR traffic corridors.",
        "Accelerate **EV public transit bus induction**, electric three-wheeler last-mile connectivity, and subsidized metro/bus feeder passes.",
    ]
    if "NO2" in city_df.columns and float(city_df["NO2"].mean()) >= 35.0:
        vehicle_actions.append(
            f"Elevated NO₂ (~{city_df['NO2'].mean():.1f} µg/m³) signals heavy traffic emissions: designate **Low-Emission Zones (LEZs)** and stagger commercial diesel freight timings."
        )
    if proj_peak > 300:
        vehicle_actions.append(
            "Keep **BS-III petrol / BS-IV diesel restrictions** and dynamic congestion pricing ready for projected Severe/Very Poor episodes."
        )

    dust_industrial_actions = [
        "Mandate **anti-smog guns, wind-barrier sheeting, and covered C&D transport** at all construction sites with IoT dust sensor compliance.",
        "Deploy **mechanized vacuum road sweeping** and treated-water sprinkling along high-PM arterial corridors.",
        "Audit peri-urban industrial stacks for cleaner fuel switching (PNG/biomass pellets) and expand **urban green buffers / green-zone tree belts**.",
    ]
    if dom_pol == "PM10":
        dust_industrial_actions.insert(
            0,
            f"Coarse dust (**PM10**) is the primary driver in {city}: prioritize unpaved road paving and construction-site dust suppression.",
        )

    seasonal_advisories = [
        f"Activate **pre-emptive winter action plans** ahead of historical peak months (**{', '.join(top_months)}**) and projected peak window (**{proj_peak_month}**).",
        "Enforce **Diwali & festival firecracker regulations**, promote community green-cracker zones, and ban open municipal solid-waste / biomass burning.",
    ]
    if city in ("Delhi", "Kolkata"):
        seasonal_advisories.append(
            "Coordinate regional **crop-residue management** (happy seeders, ex-situ bio-energy supply chains) and night-time inversion-layer patrol teams."
        )

    health_guidance = [
        "**Outdoor Activity Alerts**: Issue daily school/workplace advisories when forecast AQI exceeds 200; suspend strenuous outdoor sports for children, elderly, and asthma/cardiac patients when AQI > 300.",
        "**Respiratory Protection**: Recommend properly fitted **N95/FFP2 masks** for commuters, traffic/outdoor workers, and sensitive groups during Poor–Severe days.",
        "**Indoor & Clinical Readiness**: Encourage indoor HEPA air filtration in schools/clinics, keep windows sealed during morning/evening inversion peaks, and stock bronchodilator clinics ahead of winter.",
    ]

    return {
        "severity_tier": severity_tier,
        "tier_color": tier_color,
        "hist_mean": round(hist_mean, 1),
        "hist_peak": round(hist_peak, 1),
        "proj_mean": round(proj_mean, 1),
        "proj_peak": round(proj_peak, 1),
        "proj_peak_bucket": assign_aqi_bucket(proj_peak) or "Moderate",
        "proj_poor_pct": round(proj_poor_pct, 1),
        "proj_peak_month": proj_peak_month,
        "dominant_pollutant": dom_pol,
        "top_months": top_months,
        "pillars": {
            "Vehicle Emission Controls": vehicle_actions,
            "Construction Dust & Industrial / Green-Zone Measures": dust_industrial_actions,
            "Festival & Winter Peak Advisories": seasonal_advisories,
            "Public Health & Sensitive-Group Guidance": health_guidance,
        },
    }


def _resolve_city_forecast(
    df: pd.DataFrame,
    saved_forecasts: pd.DataFrame | None,
    saved_metrics: pd.DataFrame | None,
    city: str,
    target: str,
    horizon_days: int,
    model_choice: str,
    force_live: bool,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, ForecastResult | None, str]:
    """Return forecast table, metrics table, optional live ForecastResult, and source label."""
    horizon_months = max(1, round(horizon_days / 30))
    if not force_live and saved_forecasts is not None and model_choice.startswith("Auto"):
        sub_fc = saved_forecasts[
            (saved_forecasts["city"] == city) & (saved_forecasts["target"] == target)
        ].sort_values("date")
        if not sub_fc.empty:
            # Support both daily saved forecasts (180/365 rows) and monthly saved forecasts (6/12 rows)
            is_monthly = len(sub_fc) >= 2 and (sub_fc["date"].diff().median() >= pd.Timedelta(days=25))
            required_steps = horizon_months if is_monthly else horizon_days
            if len(sub_fc) >= required_steps:
                sliced_fc = sub_fc.head(required_steps).copy()
                sub_metrics = None
                if saved_metrics is not None:
                    sub_metrics = saved_metrics[
                        (saved_metrics["city"] == city) & (saved_metrics["target"] == target)
                    ].sort_values("rmse")
                return sliced_fc, sub_metrics, None, "Saved (`outputs/forecasts/`)"

    preferred = None if model_choice.startswith("Auto") else model_choice
    result, metrics_df = forecast_city(
        df=df,
        city=city,
        target=target,
        horizon=horizon_days,
        test_days=horizon_days,
        models=SUPPORTED_MODELS,
        preferred_model=preferred,
    )
    return result.forecast_df, metrics_df, result, "Live Model Fit"


def main() -> None:
    """Render the Streamlit AQI Analysis & Forecasting dashboard."""
    st.title("Air Quality Index (AQI) Analysis & Forecasting — Indian Cities")
    st.caption(
        "Explore multi-year CPCB National Air Quality Index (NAQI) patterns, seasonal cycles, "
        "6–12 month forecasts, and targeted public health & policy interventions."
    )

    df = _get_data()
    saved_forecasts = _load_saved_forecasts()
    saved_metrics = _load_saved_metrics()
    station_meta = _load_station_metadata()
    available_cities = sorted(df["city"].unique().tolist())

    with st.sidebar:
        st.header("Filters & Settings")
        selected_city = st.selectbox("City / Station", options=available_cities, index=0)
        city_info = station_meta.get(selected_city, {})
        if city_info:
            st.caption(
                f"Station: {city_info.get('station_name', selected_city)} "
                f"({city_info.get('climate_zone', 'CPCB Network')})"
            )

        compare_cities = st.multiselect(
            "Compare Cities",
            options=available_cities,
            default=available_cities[:4],
        )

        available_pollutants = [p for p in POLLUTANTS if p in df.columns]
        selected_metric = st.selectbox(
            "Pollutant / Metric",
            options=["AQI", *available_pollutants],
            index=0,
        )

        min_date = df["date"].min().date()
        max_date = df["date"].max().date()
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        st.divider()
        st.subheader("Forecast Horizon (6–12 Months)")
        horizon_label = st.radio(
            "Forecast Horizon",
            options=list(HORIZON_OPTIONS.keys()),
            index=0,
        )
        horizon_days = HORIZON_OPTIONS[horizon_label]
        forecast_target = st.selectbox(
            "Forecast Target",
            options=["AQI", *[p for p in available_pollutants if p in ("PM2.5", "PM10", "NO2")]],
            index=0,
        )
        model_choice = st.selectbox(
            "Model Selection",
            options=["Auto (Best RMSE)", *SUPPORTED_MODELS],
            index=0,
        )
        run_live_btn = st.button("Recompute Live Forecast", use_container_width=True)

        if st.button("Refresh Data from Raw", use_container_width=True):
            run_preprocessing()
            _get_data.clear()
            _load_saved_forecasts.clear()
            _load_saved_metrics.clear()
            st.success("Reloaded processed data.")

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_dt, end_dt = df["date"].min(), df["date"].max()

    filtered = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].copy()
    city_df = filtered[filtered["city"] == selected_city].sort_values("date")

    if city_df.empty:
        st.warning(f"No observations for {selected_city} within the selected date range.")
        return

    # Resolve forecast for KPI display, forecast tab, and policy tailoring
    fc_df, fc_metrics_df, live_result, fc_source = None, None, None, ""
    fc_error: str | None = None
    try:
        with st.spinner(f"Loading {horizon_label} forecast for {selected_city} ({forecast_target})..."):
            fc_df, fc_metrics_df, live_result, fc_source = _resolve_city_forecast(
                df=df,
                saved_forecasts=saved_forecasts,
                saved_metrics=saved_metrics,
                city=selected_city,
                target=forecast_target,
                horizon_days=horizon_days,
                model_choice=model_choice,
                force_live=run_live_btn,
            )
    except Exception as exc:
        fc_error = str(exc)

    # Top KPI Row: Average AQI, Peak AQI, Dominant Pollutant, Best Model & Error Metric
    avg_aqi = float(city_df["AQI"].mean())
    peak_idx = city_df["AQI"].idxmax()
    peak_aqi = float(city_df.loc[peak_idx, "AQI"])
    peak_date_str = pd.Timestamp(city_df.loc[peak_idx, "date"]).strftime("%Y-%m-%d")
    dom_pollutant = (
        str(city_df["dominant_pollutant"].dropna().mode().iloc[0])
        if "dominant_pollutant" in city_df.columns and not city_df["dominant_pollutant"].dropna().empty
        else "N/A"
    )
    dom_mean_str = (
        f"Mean {city_df[dom_pollutant].mean():.1f} µg/m³"
        if dom_pollutant in city_df.columns
        else "CPCB Sub-Index"
    )

    if fc_metrics_df is not None and not fc_metrics_df.empty:
        best_row = fc_metrics_df.sort_values("rmse").iloc[0]
        best_model_name = str(best_row["model"])
        best_error_str = f"RMSE {best_row['rmse']:.1f} | MAE {best_row['mae']:.1f} | MAPE {best_row['mape']:.1f}%"
    elif live_result is not None:
        best_model_name = live_result.model_name
        best_error_str = (
            f"RMSE {live_result.metrics['rmse']:.1f} | MAE {live_result.metrics['mae']:.1f}"
        )
    else:
        best_model_name = "Unavailable"
        best_error_str = "Run forecasting pipeline"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(f"{selected_city} Average AQI", f"{avg_aqi:.1f}")
        st.markdown(_render_aqi_badge(avg_aqi), unsafe_allow_html=True)
    with k2:
        st.metric("Peak AQI", f"{peak_aqi:.0f}", delta=f"Recorded {peak_date_str}", delta_color="off")
    with k3:
        st.metric("Dominant Pollutant", dom_pollutant, delta=dom_mean_str, delta_color="off")
    with k4:
        st.metric(f"Best Model ({forecast_target})", best_model_name, delta=best_error_str, delta_color="off")

    tab_trends, tab_seasonal, tab_forecast, tab_policy = st.tabs(
        [
            "Historical Trends & Pollutants",
            "Seasonal & City Comparison",
            f"Forecast ({horizon_label})",
            "Policy & Public Health Recommendations",
        ]
    )

    with tab_trends:
        st.plotly_chart(
            build_timeseries_plotly(city_df, metric=selected_metric, show_rolling=True),
            use_container_width=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(build_category_breakdown_plotly(city_df), use_container_width=True)
        with c2:
            st.plotly_chart(
                build_pollutant_corr_plotly(city_df, city=selected_city),
                use_container_width=True,
            )

    with tab_seasonal:
        comp_df = filtered[filtered["city"].isin(compare_cities or [selected_city])]
        st.plotly_chart(build_seasonal_plotly(comp_df), use_container_width=True)
        st.plotly_chart(_build_monthly_cycle_plotly(comp_df, metric=selected_metric), use_container_width=True)
        st.subheader("City Summary Statistics")
        st.dataframe(compute_city_summary(comp_df), use_container_width=True, hide_index=True)

    with tab_forecast:
        full_city_df = df[df["city"] == selected_city].sort_values("date")
        if fc_error:
            st.error(f"Could not generate forecast for {selected_city}: {fc_error}")
        elif fc_df is not None:
            st.caption(f"Source: {fc_source} | Horizon: {horizon_label}")
            if live_result is not None:
                fig_fc = build_forecast_plotly(full_city_df, live_result, history_days=365)
            else:
                model_label = str(fc_df["model_name"].iloc[0]) if "model_name" in fc_df.columns else best_model_name
                fig_fc = _build_saved_forecast_plotly(
                    full_city_df,
                    fc_df,
                    city=selected_city,
                    target=forecast_target,
                    model_name=model_label,
                    history_days=365,
                )
            st.plotly_chart(fig_fc, use_container_width=True)

            col_m, col_f = st.columns([1, 1.35])
            with col_m:
                st.subheader("Model Evaluation (RMSE / MAE / MAPE)")
                if fc_metrics_df is not None:
                    st.dataframe(fc_metrics_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No saved metrics table found; click 'Recompute Live Forecast' to generate.")
            with col_f:
                st.subheader(f"{horizon_label} Forecast Table ({forecast_target})")
                st.dataframe(fc_df, use_container_width=True, hide_index=True)
                target_slug = forecast_target.lower().replace(".", "")
                st.download_button(
                    label="Download Forecast CSV",
                    data=fc_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"forecast_{selected_city.lower().replace(' ', '_')}_{target_slug}_{horizon_days}d.csv",
                    mime="text/csv",
                )

    with tab_policy:
        aqi_fc_for_policy = fc_df if forecast_target == "AQI" else (
            saved_forecasts[
                (saved_forecasts["city"] == selected_city) & (saved_forecasts["target"] == "AQI")
            ].head(horizon_days)
            if saved_forecasts is not None
            else None
        )
        policy = _generate_policy_recommendations(selected_city, city_df, aqi_fc_for_policy)

        st.subheader(f"Policy & Public Health Recommendations — {selected_city}")
        st.markdown(
            f"**Projected Risk Tier:** "
            f"<span style='background-color:{policy['tier_color']};color:white;padding:3px 10px;"
            f"border-radius:10px;font-weight:600;'>{policy['severity_tier']}</span>",
            unsafe_allow_html=True,
        )

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Historical Mean AQI", f"{policy['hist_mean']:.1f}")
        p2.metric("Projected Mean AQI", f"{policy['proj_mean']:.1f}")
        p3.metric(
            "Projected Peak AQI",
            f"{policy['proj_peak']:.1f}",
            delta=f"{policy['proj_peak_bucket']} ({policy['proj_peak_month']})",
            delta_color="off",
        )
        p4.metric("Projected Poor+ Days", f"{policy['proj_poor_pct']:.1f}%")

        st.divider()
        left_col, right_col = st.columns(2)
        pillar_items = list(policy["pillars"].items())
        for idx, (pillar_title, bullets) in enumerate(pillar_items):
            target_col = left_col if idx % 2 == 0 else right_col
            with target_col:
                with st.container(border=True):
                    st.markdown(f"#### {pillar_title}")
                    for item in bullets:
                        st.markdown(f"- {item}")


if __name__ == "__main__":
    main()
