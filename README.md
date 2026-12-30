# Air Quality Index (AQI) Analysis & Forecasting – Indian Cities

An end-to-end, modular Python analytics and forecasting pipeline for **Central Pollution Control Board (CPCB) National Air Quality Index (NAQI)** monitoring across major Indian cities (**Delhi, Mumbai, Kolkata, Bengaluru**, and expandable to any CPCB station).

---

## Project Structure

```text
AQI/
├── data/
│   ├── raw/
│   │   └── generate_sample_data.py   # Fallback synthetic CPCB-style dataset generator
│   └── processed/                    # Cleaned daily/monthly CSVs & data quality report
├── src/
│   ├── __init__.py
│   ├── config.py                     # Paths, CPCB breakpoints, station profiles, logging
│   ├── preprocessing.py              # Cleaning, outlier removal, imputation, aggregation
│   ├── eda.py                        # Statistical summaries, Matplotlib/Seaborn & Plotly charts
│   └── forecasting.py                # Chronological backtesting, ADF, SARIMAX & Prophet
├── dashboard/
│   └── app.py                        # Interactive Streamlit & Plotly dashboard + Policy Engine
├── outputs/
│   ├── figures/                      # Publication-ready PNG figures & eda_summary.json
│   └── forecasts/                    # Forecast CSVs, model_metrics.csv & ADF diagnostics
├── tests/
│   ├── __init__.py
│   ├── test_config.py                # Unit tests for CPCB NAQI math & IMD seasons
│   ├── test_preprocessing.py         # Unit tests for cleaning, deduplication & imputation
│   └── test_forecasting.py           # Unit tests for splits, metrics & forecast shapes
├── run_pipeline.py                   # Unified CLI runner (Preprocessing -> EDA -> Forecasting)
├── requirements.txt
└── README.md
```

---

## CPCB National Air Quality Index (NAQI) Methodology

This project follows the official **CPCB NAQI** specification defined in [`src/config.py`](src/config.py):

1. **Monitored Pollutants**: `PM2.5`, `PM10`, `NO2`, `SO2`, `O3`, `NH3` (in µg/m³) and `CO` (in mg/m³).
2. **Sub-Index Calculation**: Each pollutant concentration $C_p$ is linearly interpolated between its CPCB concentration breakpoints $(B_{\text{low}}, B_{\text{high}})$ and index bounds $(I_{\text{low}}, I_{\text{high}})$:
   $$I_p = I_{\text{low}} + \frac{C_p - B_{\text{low}}}{B_{\text{high}} - B_{\text{low}}} \cdot (I_{\text{high}} - I_{\text{low}})$$
3. **Composite AQI Rule**: A valid daily CPCB AQI requires **at least 3 pollutants**, including **at least one particulate metric (`PM2.5` or `PM10`)**. The composite AQI is the maximum of the valid sub-indices, and the pollutant yielding that maximum is recorded as `dominant_pollutant`.
4. **Official CPCB AQI Categories**:
   - **Good (`0–50`)**: Minimal health impact.
   - **Satisfactory (`51–100`)**: Minor breathing discomfort to sensitive people.
   - **Moderate (`101–200`)**: Breathing discomfort to people with lung/heart disease.
   - **Poor (`201–300`)**: Breathing discomfort to most people on prolonged exposure.
   - **Very Poor (`301–400`)**: Respiratory illness on prolonged exposure.
   - **Severe (`401–500`)**: Affects healthy people and seriously impacts those with existing diseases.
5. **IMD Seasons**: Calendar months are grouped into `Winter` (Dec–Feb), `Summer` (Mar–May), `Monsoon` (Jun–Sep), and `Post-Monsoon` (Oct–Nov).

---

## Pipeline Stages

### 1. Data Ingestion & Preprocessing (`src/preprocessing.py`)
- Discovers local CPCB `.csv` and `.json` datasets in `data/raw/`. If none exist, automatically generates a realistic multi-year CPCB fallback dataset via `data/raw/generate_sample_data.py`.
- Normalizes column aliases (`Timestamp`, `PM2_5`, `StationName`, `Bangalore` $\rightarrow$ `Bengaluru`), parses dates into a `DatetimeIndex`, and merges duplicate `(city, station, date)` records.
- Detects and cleans invalid/negative sensor readings and extreme telemetry spikes using **domain-aware bounds** (`POLLUTANT_BOUNDS`) combined with **per-city Tukey IQR + MAD Z-score** statistical checks.
- Imputes missing values using **time-aware interpolation** (`method="time"`) followed by hierarchical **`(station, season)` $\rightarrow$ `(city, season)` $\rightarrow$ `city`** medians.
- Outputs `data/processed/aqi_cleaned.csv`, `data/processed/aqi_monthly_city.csv`, and `data/processed/data_quality_summary.json`, printing a full before/after missingness report.

### 2. Exploratory Data Analysis (`src/eda.py`)
- Generates publication-ready Matplotlib/Seaborn figures in `outputs/figures/`:
  - Multi-year AQI trends with **Monsoon Dip (`Jun–Sep`)** and **Festival & Winter Inversion (`Oct–Jan`)** shading (`aqi_timeseries_by_city.png`).
  - Dual-panel IMD seasonal and monthly boxplots (`aqi_seasonal_distribution.png`).
  - Pollutant correlation heatmap (`pollutant_correlation_heatmap.png`) and multi-city KDE distributions (`pollutant_distributions.png`).
  - City & peak-month high-risk ranking (`high_risk_city_ranking.png`), CPCB category shares (`aqi_category_breakdown.png`), and monthly heatmap (`monthly_aqi_heatmap.png`).
- Produces a structured policy findings summary (`outputs/figures/eda_summary.json`).

### 3. Model Comparison & Forecasting (`src/forecasting.py`)
Forecasts city-level **AQI** and key pollutants (such as **PM2.5**) for **6–12 months** (`6–12` monthly steps or `180–365` daily steps):
- **Chronological Split**: Holds out the last 6–12 months (`test_periods`) strictly in time order without shuffling.
- **ARIMA / SARIMAX**:
  - Runs the **Augmented Dickey-Fuller (ADF)** stationarity test (`check_stationarity_adf`) to select differencing order $d \in \{0, 1\}$.
  - Evaluates candidate orders `(1, d, 1)` and `(2, d, 1)` via AIC with seasonal terms (`s=12` for monthly data; `s=7` + annual Fourier harmonics for daily data).
- **Prophet**:
  - Fits additive Indian seasonality with custom `is_monsoon` (`Jun–Sep`) and `is_inversion_season` (`Oct–Jan`) regressors, plus Indian festival windows (**Diwali**, **Dussehra**, **Holi**) whenever dates overlap the active window.
- **Model Selection**: Evaluates candidates using **RMSE**, **MAE**, **MAPE**, $R^2$, and CPCB **Bucket Accuracy**, selects the lowest-RMSE model per `(city, target)`, refits on full history, and saves forecasts with 95% confidence intervals to `outputs/forecasts/`.

---

## Setup & Usage

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```
*(Python 3.10–3.12 is recommended for prebuilt `prophet` wheels.)*

### 2. Run the Full End-to-End Pipeline
Run preprocessing, EDA, and 12-month forecasting across major Indian cities:
```bash
python run_pipeline.py --horizon 12 --cities Delhi Mumbai Kolkata Bengaluru
```
Other common options:
```bash
# 6-month monthly forecast for AQI and PM2.5
python run_pipeline.py --horizon 6 --targets AQI PM2.5

# 365-day daily forecast (Prophet + SARIMAX)
python run_pipeline.py --freq D --horizon 365 --test-periods 180

# Expand to additional CPCB cities configured in src/config.py
python run_pipeline.py --horizon 12 --cities Delhi Mumbai Kolkata Bengaluru Chennai Hyderabad
```

### 3. Run Individual Stages (Optional)
```bash
python src/preprocessing.py
python src/eda.py
python src/forecasting.py --freq M --horizon 12 --test-periods 6
```

### 4. Launch the Interactive Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```
The dashboard provides:
- Sidebar filters for city/station, pollutant/metric, date range, and 6- or 12-month horizon.
- KPI cards (Average AQI, Peak AQI, Dominant Pollutant, Best Model & RMSE/MAE/MAPE).
- Interactive Plotly charts for trends, seasonal/monthly comparisons, and forecasts with 95% uncertainty bands.
- A dynamic **Policy & Public Health Recommendations** tab covering PUCC/EV transit controls, construction dust & green-zone measures, festival/winter advisories, and N95/sensitive-group health alerts.

### 5. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```
