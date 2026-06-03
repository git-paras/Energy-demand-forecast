# ⚡ 168-Hour European Energy Grid Forecaster

<!-- HERO IMAGE — replace with your dashboard screenshot or GIF -->

> **A production-grade, autoregressive machine learning pipeline that predicts hourly electricity demand for the German national grid 7 days into the future — and translates raw forecasts into actionable industrial energy scheduling recommendations.**

---

## TL;DR

- **Goal** — Predict 168 hours of continuous German grid demand (MW) at hourly resolution using real, live API data from the official German grid regulator (SMARD.de)
- **Architecture** — Autoregressive XGBoost with a custom recursive inference engine; each predicted hour feeds forward as a lag input for subsequent hours, simulating true production deployment
- **Result** — **1,457 MW MAE (~2.6% of mean demand)**, validated with TimeSeriesSplit cross-validation — a **41% improvement** over a naive weekly persistence baseline, stable across all 7 forecast days

---

## Live Demo

🔗 **[View the live dashboard →](https://german-energy-demand-forecast.streamlit.app/)**

<!-- DASHBOARD SCREENSHOTS — replace placeholders with your actual screenshots -->
| Forecast Tab | Model Performance Tab | Recommendation Tab |
|:---:|:---:|:---:|
| ![Forecast](assets/1_.png) | ![Performance](assets/2.png) | ![Recommendation](assets/3.png) |

---

## Business Context & Objective

### The Problem

Short-term grid forecasting (1–24 hours) is a solved problem. **Week-ahead forecasting is fundamentally harder** for two reasons:

**Compounding error** — any autoregressive model feeds its own predictions back as inputs. Small errors in hour 1 propagate and amplify by hour 168. A naive recursive approach degrades catastrophically by day 4–5.

**Industrial stakes** — electricity spot prices on the EPEX exchange are directly correlated with grid demand. A manufacturing plant running energy-intensive operations during a demand peak can pay 3–5x the off-peak rate. For heavy industry, a 7-day demand forecast translates directly into millions in avoidable energy costs.

Grid operators need accurate week-ahead forecasts to:
- Pre-position generation capacity and avoid blackouts
- Schedule cross-border electricity imports/exports
- Signal price signals to industrial consumers for demand response

### The Solution

This pipeline goes beyond prediction. It fetches live grid data every hour, generates a 168-hour demand forecast using a trained XGBoost model, and outputs a concrete business recommendation — identifying the optimal 12-hour window for heavy industrial batch processing based on the lowest predicted grid load period of the week.

---

## Data & Feature Engineering

### The Dataset

| Source | Data | Coverage | Frequency |
|--------|------|----------|-----------|
| [SMARD.de](https://www.smard.de) — German Federal Grid Regulator | Actual grid consumption (Realisierter Stromverbrauch, Filter ID 410) | 2019–2024 | Hourly |
| [Open-Meteo](https://open-meteo.com) — Historical & Forecast API | Temperature, wind speed (Berlin, Munich, Cologne) | 2019–present + 8-day forecast | Hourly |

**52,297 hourly observations** after cleaning, merging on UTC timestamp index, and forward-filling sparse gaps (<0.2% of data).

---

### Feature Categories

**Category 1 — Deterministic Calendar Features**

Raw timestamps carry no mathematical meaning for a tree-based model. `2024-12-31` and `2024-01-01` are numerically distant but temporally adjacent. The solution is cyclical encoding:

```
hour_sin = sin(2π × hour / 24)
hour_cos = cos(2π × hour / 24)
doy_sin  = sin(2π × day_of_year / 365)
doy_cos  = cos(2π × day_of_year / 365)
```

This wraps time into a circle — hour 23 and hour 0 are correctly represented as close. The same transformation is applied to day-of-week to capture the Monday–Sunday cycle.

Beyond standard calendar features, custom German-specific logic was implemented:
- **`is_public_holiday`** — full German federal holiday calendar via the `holidays` library
- **`is_bridge_day`** — Brückentag detection (Mondays/Fridays adjacent to public holidays, where factories partially shut down)
- **`days_until_christmas`** (capped at 30) — captures the industrial ramp-down through late December
- **`days_since_new_year`** (capped at 30) — captures the post-holiday ramp-up through January

These proximity features explain the ~10,000–15,000 MW demand drops that STL decomposition flagged as unexplained residuals.

---

**Category 2 — Meteorological Features**

Raw temperature has a non-linear U-shaped relationship with demand — both extreme cold (heating) and extreme heat (air conditioning) drive consumption up. A linear model cannot capture this directly.

**Heating Degree Days (HDD)** linearizes the cold-weather relationship:
```
HDD = max(0, 15°C − temperature_avg)
```
When temperature is above 15°C, HDD = 0 (no heating load). At 5°C, HDD = 10 — representing significant heating demand. A squared temperature term (`temp_sq`) captures the right-tail cooling effect separately.

**Wind feature experiment** — an A/B test was conducted training two models: one with wind speed averaged across Berlin, Munich, and Cologne, one without. The no-wind model consistently outperformed (+2% MAE improvement) because Germany's wind generation is dominated by northern coastal regions (Schleswig-Holstein, Lower Saxony) — not the central/southern cities measured. The wind feature was excluded from the final model.

---

**Category 3 — Autoregressive Lag Features**

The ACF/PACF analysis confirmed strong direct autocorrelation at specific intervals:

| Feature | Lookback | Role |
|---------|----------|------|
| `lag_168h` | 7 days | **Primary anchor** — same hour last week. Always sourced from actual historical data, never from predictions. Prevents error compounding. |
| `lag_24h` | 1 day | **Momentum** — same hour yesterday. Fed from actual data for hours 1–24, then from model predictions. |
| `lag_48h` | 2 days | Secondary momentum signal |
| `lag_144h` | 6 days | Mid-week pattern anchor |
| `rolling_mean_168h` | 7-day window | Captures weekly baseline level. Always computed from actuals (safe). |

---

## ⚠ Key Engineering Challenges

### Challenge 1 — Resolving Horizon Leakage

During evaluation, the model initially showed suspiciously strong Day 1 performance. Investigation revealed the cause: **pre-computed `rolling_mean_24h` and `rolling_std_24h` columns in the feature matrix contained future information.**

These features were computed across the entire dataset before the train/test split. During evaluation, when predicting hour `t`, the rolling mean at row `t` was calculated using hours `t-23` through `t` — including the current hour's actual demand value. The model was effectively seeing the answer.

**The fix** — these features were removed entirely from the final model. The evaluation was rewritten as a true recursive simulation: no pre-computed columns, every lag feature explicitly updated at each step using only values available at inference time. The honest MAE after fixing the leakage was **1,457 MW** vs the inflated 1,156 MW — a difference worth catching.

```python
# Incorrect — leaks future data through pre-computed columns
y_pred = model.predict(X_test)

# Correct — explicit recursive update at each horizon step
for h in range(HORIZON):
    row["lag_24h"] = full_history[-24]   # actual or previously predicted
    row["lag_48h"] = full_history[-48]
    pred = model.predict(row)[0]
    full_history.append(pred)            # feed forward
```

---

### Challenge 2 — Beating the Recursive Trap

The core challenge of week-ahead autoregressive forecasting is **error compounding**. Each prediction becomes an input for the next — errors accumulate and the forecast degrades exponentially by day 7 in naive implementations.

The solution was architectural: **`lag_168h` as a stabilising anchor.**

Unlike `lag_24h` (which references a predicted value by hour 25), `lag_168h` always references an **actual observed historical value** — the same hour exactly one week ago. No matter how far into the 168-hour forecast window, this feature is always grounded in reality.

The per-day MAE evaluation confirmed this works:

<!-- MAE BY DAY CHART — replace with your actual screenshot -->
![MAE by Forecast Day](assets/mae_by_day.png)

The error profile is remarkably flat. Day 5 is the hardest (1,607 MW) — all short lags are compounding and `lag_168h` hasn't fully compensated yet. By Day 7, the weekly anchor kicks in strongly and performance recovers to 1,430 MW. The total spread across 7 days is only **349 MW** — evidence that the architecture successfully contains recursive error growth.

---

## Model Performance & Evaluation

### Final Metrics

| Metric | Value |
|--------|-------|
| MAE | **1,457 MW** |
| RMSE | **1,923 MW** |
| MAPE | **~2.6% of mean demand** |
| Forecast Horizon | 168 hours (7 days) |
| Validation Method | TimeSeriesSplit, 5 folds (no temporal leakage) |

### Baseline Comparison

| Model | MAE (MW) | RMSE (MW) | vs Naive |
|-------|----------|-----------|----------|
| Naive Baseline (lag_168h only) | 2,482 | 3,951 | — |
| Ridge Regression | 1,990 | 2,567 | −20% |
| Long-term XGBoost (no short lags) | 1,723 | — | −31% |
| **Final XGBoost (autoregressive)** | **1,457** | **1,923** | **−41%** |

The long-term batch model (trained without short-horizon lag features for simpler deployment) was tested as an alternative. Despite its architectural simplicity, it was outperformed by the autoregressive model on **every single forecast day**, confirming that the recursive inference complexity is justified.

Hyperparameter optimisation was performed using **Optuna Bayesian search** over 30 trials, tuning: `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `min_child_weight`, `gamma`, `reg_alpha`, `reg_lambda`.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    DATA PIPELINE                        │
│  SMARD.de API ──────────────────┐                       │
│  (52,297 hourly observations)   ├──► Merge on UTC index │
│  Open-Meteo API ────────────────┘    ► Clean & validate │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│                FEATURE ENGINEERING                      │
│  Cyclical time encoding  │  Heating Degree Days         │
│  German holiday flags    │  Autoregressive lags         │
│  Bridge day detection    │  Rolling windows             │
│  Covid anomaly flag      │  Long-term trend index       │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│               MODEL TRAINING & TUNING                   │
│  Naive baseline → Ridge → XGBoost                       │
│  TimeSeriesSplit (5 folds) │ Optuna (30 trials)         │
│  A/B wind feature experiment                            │
│  Leakage detection & fix                                │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│            RECURSIVE INFERENCE ENGINE                   │
│  Load xgb_final.json                                    │
│  Fetch live SMARD actuals (last 336 hours)              │
│  Fetch Open-Meteo 7-day weather forecast                │
│  For h in range(168):                                   │
│      build_feature_row(full_history, weather[h])        │
│      pred = model.predict(row)                          │
│      full_history.append(pred)  # feed forward          │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│              STREAMLIT DASHBOARD                        │
│  📈 Live 7-day forecast chart                           │
│  📊 Model performance & feature importance              │
│  💡 Industrial energy arbitrage recommendation          │
└─────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```
energy-forecaster/
│
├── app.py                          # Streamlit dashboard — main entry point
├── requirements.txt
├── README.md
│
├── src/
│   ├── fetch_smard.py              # SMARD.de API client
│   ├── fetch_weather.py            # Open-Meteo API client
│   ├── merge_data.py               # Temporal merge & validation
│   ├── feature_engineering.py      # Full feature pipeline
│   ├── forecast.py                 # Recursive inference engine
│   └── recommendation.py          # Business insight generator
│
├── notebooks/
│   ├── 02_eda.ipynb                # EDA, decomposition, ACF/PACF
│   ├── hyperparameter_tuning.ipynb # Optuna tuning
│   └── training_model.ipynb        # Model training & evaluation
│
└── models/
    └── xgb_final.json              # Production model artifact (4MB)
```

> **Note** — The `data/` directory is excluded from this repository. Running the pipeline scripts will regenerate all datasets from the public APIs.

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/energy-forecaster.git
cd energy-forecaster

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the dashboard
streamlit run app.py
```

The app will open at `http://localhost:8501`. On first load it fetches live data from SMARD and Open-Meteo (~30 seconds). Subsequent loads within the hour use cached data instantly.

> **To regenerate the training data from scratch** (optional — model is pre-trained):
> ```bash
> python src/fetch_smard.py
> python src/fetch_weather.py
> python src/merge_data.py
> python src/feature_engineering.py
> ```

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data sourcing | `requests`, `openmeteo-requests`, `requests-cache` |
| Data wrangling | `pandas`, `numpy` |
| Feature engineering | `holidays`, `scikit-learn` |
| Modeling | `xgboost`, `scikit-learn` |
| Hyperparameter tuning | `optuna` |
| Visualization | `plotly` |
| Dashboard | `streamlit` |
| Model persistence | XGBoost native JSON format |

---

## Acknowledgements

- **[SMARD.de](https://www.smard.de)** — Bundesnetzagentur (German Federal Network Agency) for open access to real grid data
- **[Open-Meteo](https://open-meteo.com)** — Free historical and forecast weather API

---

*Built as a demonstration of end-to-end ML engineering — from raw API data to a deployed, production-style forecasting system.*
