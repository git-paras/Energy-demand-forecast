import pandas as pd
import numpy as np
import xgboost as xgb
import requests
import openmeteo_requests
import requests_cache
from retry_requests import retry
from datetime import datetime, timezone, timedelta

EXCLUDE_COLS = ["load_mw", "temperature_avg", "rolling_mean_24h", "rolling_std_24h"]
BASE_TEMP    = 15.0
HORIZON      = 168  # 7 days in hours

LOCATIONS = {
    "berlin":  {"lat": 52.52,  "lon": 13.40},
    "munich":  {"lat": 48.14,  "lon": 11.58},
    "cologne": {"lat": 50.94,  "lon":  6.96},
}


def fetch_recent_actuals(hours: int = 336) -> pd.DataFrame:
    """
    Fetches the last `hours` of actual demand from SMARD.
    We need at least 168 hours of actuals to seed the lag features.
    We fetch 336 (2 weeks) for the historical chart display.
    """
    # Get SMARD index to find latest available timestamps
    index_url = "https://www.smard.de/app/chart_data/410/DE/index_hour.json"
    resp      = requests.get(index_url, timeout=30)
    resp.raise_for_status()
    timestamps = resp.json().get("timestamps", [])

    # Take the last few chunks — each chunk covers roughly a week
    recent_ts = timestamps[-6:]
    all_data  = []

    for ts in recent_ts:
        url  = f"https://www.smard.de/app/chart_data/410/DE/410_DE_hour_{ts}.json"
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            continue
        series = resp.json().get("series", [])
        if not series:
            continue
        df_chunk = pd.DataFrame(series, columns=["timestamp_ms", "load_mw"])
        all_data.append(df_chunk)

    df = pd.concat(all_data, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df.set_index("timestamp").drop(columns=["timestamp_ms"])
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna()

    # Return last N hours
    return df.iloc[-hours:]


def fetch_forecast_weather() -> pd.DataFrame:
    """
    Fetches 7-day weather forecast from Open-Meteo for the next 168 hours.
    This is what we feed as exogenous variables during inference.
    """
    cache_session  = requests_cache.CachedSession(".weather_cache", expire_after=3600)
    retry_session  = retry(cache_session, retries=3, backoff_factor=0.2)
    client         = openmeteo_requests.Client(session=retry_session)

    url    = "https://api.open-meteo.com/v1/forecast"
    dfs    = []

    for name, coords in LOCATIONS.items():
        params = {
            "latitude":  coords["lat"],
            "longitude": coords["lon"],
            "hourly":    ["temperature_2m", "wind_speed_10m"],
            "timezone":  "UTC",
            "forecast_days": 8,
        }
        responses = client.weather_api(url, params=params)
        hourly    = responses[0].Hourly()

        timestamps = pd.date_range(
            start=pd.Timestamp(hourly.Time(), unit="s", tz="UTC"),
            end=pd.Timestamp(hourly.TimeEnd(), unit="s", tz="UTC"),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
        dfs.append(pd.DataFrame({
            f"temp_{name}": hourly.Variables(0).ValuesAsNumpy(),
            f"wind_{name}": hourly.Variables(1).ValuesAsNumpy(),
        }, index=timestamps))

    df_weather                = pd.concat(dfs, axis=1)
    df_weather["temperature_avg"] = df_weather[[c for c in df_weather.columns if c.startswith("temp_")]].mean(axis=1)
    df_weather["wind_speed_avg"]  = df_weather[[c for c in df_weather.columns if c.startswith("wind_")]].mean(axis=1)

    return df_weather[["temperature_avg", "wind_speed_avg"]].iloc[:HORIZON]


def build_feature_row(
    ts:            pd.Timestamp,
    full_history:  list,
    weather_row:   pd.Series,
    feature_cols:  list,
) -> pd.DataFrame:
    """
    Builds one feature row for a single forecast hour.
    This is called inside the for loop for each of the 168 hours.
    """
    import holidays
    de_holidays = holidays.Germany(years=range(2019, 2027))

    local_ts  = ts.tz_convert("Europe/Berlin")
    date_only = local_ts.date()

    def days_until_christmas(d):
        christmas = d.replace(month=12, day=25)
        if d > christmas:
            christmas = christmas.replace(year=d.year + 1)
        return min((christmas - d).days, 30)

    def days_since_new_year(d):
        return min((d - d.replace(month=1, day=1)).days, 30)

    def is_bridge(d):
        try:
            if d.weekday() == 0:
                return int(d.replace(day=d.day + 1) in de_holidays)
            if d.weekday() == 4:
                return int(d.replace(day=d.day - 1) in de_holidays)
        except ValueError:
            pass
        return 0

    temp    = weather_row["temperature_avg"]
    doy     = ts.day_of_year
    hour    = ts.hour
    dow     = ts.dayofweek

    row = {
        "lag_24h":              full_history[-24]  if len(full_history) >= 24  else full_history[-1],
        "lag_48h":              full_history[-48]  if len(full_history) >= 48  else full_history[-1],
        "lag_144h":             full_history[-144] if len(full_history) >= 144 else full_history[-1],
        "lag_168h":             full_history[-168] if len(full_history) >= 168 else full_history[-1],
        "rolling_mean_168h":    np.mean(full_history[-168:]) if len(full_history) >= 168 else np.mean(full_history),
        "hour":                 hour,
        "dayofweek":            dow,
        "month":                ts.month,
        "year":                 ts.year,
        "is_weekend":           int(dow >= 5),
        "hour_sin":             np.sin(2 * np.pi * hour / 24),
        "hour_cos":             np.cos(2 * np.pi * hour / 24),
        "doy_sin":              np.sin(2 * np.pi * doy / 365),
        "doy_cos":              np.cos(2 * np.pi * doy / 365),
        "dayofweek_sin":        np.sin(2 * np.pi * dow / 7),
        "dayofweek_cos":        np.cos(2 * np.pi * dow / 7),
        "is_holiday":           int(date_only in de_holidays),
        "is_bridge_day":        is_bridge(date_only),
        "days_until_christmas": days_until_christmas(date_only),
        "days_since_new_year":  days_since_new_year(date_only),
        "hdd":                  max(0, BASE_TEMP - temp),
        "temp_sq":              temp ** 2,
        "is_covid":             0,
        "time_index":           52297 + len(full_history),
        "wind_speed_avg":       weather_row["wind_speed_avg"],
    }

    # Only keep columns the model was trained on
    row_filtered = {k: v for k, v in row.items() if k in feature_cols}
    return pd.DataFrame([row_filtered], columns=feature_cols)


def generate_forecast(model_path: str = "models/xgb_final.json") -> tuple:
    """
    Main function — loads model, fetches data, runs recursive inference.
    Returns:
        df_actuals:  DataFrame of recent actual demand (for chart history)
        df_forecast: DataFrame of 168-hour forecast with timestamps
    """
    # Load model
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    feature_cols = model.get_booster().feature_names

    print("Fetching recent actuals...")
    df_actuals = fetch_recent_actuals(hours=336)

    print("Fetching forecast weather...")
    df_weather = fetch_forecast_weather()

    # Seed history with last 168 actual demand values
    full_history = list(df_actuals["load_mw"].values)

    # Generate forecast timestamps starting from next hour
    last_actual_ts = df_actuals.index[-1]
    forecast_times = [last_actual_ts + timedelta(hours=h+1) for h in range(HORIZON)]

    predictions = []
    print("Running recursive inference...")

    for h, ts in enumerate(forecast_times):
        # Get weather for this hour
        if ts in df_weather.index:
            weather_row = df_weather.loc[ts]
        else:
            # Fallback: use nearest available weather hour
            nearest = df_weather.index[np.argmin(np.abs(df_weather.index - ts))]
            weather_row = df_weather.loc[nearest]

        row  = build_feature_row(ts, full_history, weather_row, feature_cols)
        pred = model.predict(row)[0]
        predictions.append(pred)
        full_history.append(pred)

    df_forecast = pd.DataFrame({
        "timestamp": forecast_times,
        "load_mw":   predictions,
    }).set_index("timestamp")

    return df_actuals, df_forecast