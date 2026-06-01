import openmeteo_requests
import requests_cache
import pandas as pd
import numpy as np
import os
from retry_requests import retry

# ── Weather stations: major German industrial/population hubs ─────────────────
# We pull weather for 3 cities and average them.
# Why multiple cities? Germany is large — Berlin weather ≠ Munich weather.
# Averaging gives a more representative "national" weather signal.
LOCATIONS = {
    "berlin":  {"lat": 52.52,  "lon": 13.40},
    "munich":  {"lat": 48.14,  "lon": 11.58},
    "cologne": {"lat": 50.94,  "lon": 6.96},
}

# Date range — must match your energy data
START_DATE = "2019-01-06"   # matching actual start of SMARD data
END_DATE   = "2024-12-31"

def build_client():
    """
    Build the Open-Meteo API client with caching and auto-retry.
    
    Caching: saves API responses locally so if you run the script twice,
    it doesn't re-download everything — it reads from the local cache.
    
    Retry: if the API times out or hiccups, it automatically tries again
    instead of crashing.
    """
    cache_session = requests_cache.CachedSession(
        '.weather_cache',   # cache stored in a hidden folder in your project
        expire_after=-1     # -1 means cache never expires
    )
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    return openmeteo_requests.Client(session=retry_session)


def fetch_weather_for_location(client, name: str, lat: float, lon: float) -> pd.DataFrame:
    """
    Fetches hourly temperature and wind speed for one city.
    
    Open-Meteo's 'archive' endpoint gives historical weather data going back decades.
    It's free and doesn't require an API key.
    """
    print(f"  Fetching weather for {name}...")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ["temperature_2m", "wind_speed_10m"],
        # temperature_2m = temperature at 2 metres above ground (standard measurement)
        # wind_speed_10m = wind speed at 10 metres above ground (standard measurement)
        "timezone": "UTC"   # keep everything in UTC to match energy data
    }

    responses = client.weather_api(url, params=params)
    response = responses[0]  # one location = one response

    # Extract the hourly data block
    hourly = response.Hourly()

    # Build a DataFrame from the response
    # Open-Meteo returns timestamps as a range — we reconstruct it manually
    timestamps = pd.date_range(
        start=pd.Timestamp(hourly.Time(), unit="s", tz="UTC"),
        end=pd.Timestamp(hourly.TimeEnd(), unit="s", tz="UTC"),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"    # don't include the end boundary
    )

    df = pd.DataFrame({
        "timestamp": timestamps,
        f"temp_{name}":       hourly.Variables(0).ValuesAsNumpy(),  # temperature
        f"wind_{name}":       hourly.Variables(1).ValuesAsNumpy(),  # wind speed
    })

    df = df.set_index("timestamp")
    return df


def fetch_all_weather() -> pd.DataFrame:
    """
    Fetches weather for all cities and averages them into one national signal.
    """
    client = build_client()
    all_dfs = []

    for name, coords in LOCATIONS.items():
        df_loc = fetch_weather_for_location(client, name, coords["lat"], coords["lon"])
        all_dfs.append(df_loc)

    # Combine all cities side by side into one wide DataFrame
    df_combined = pd.concat(all_dfs, axis=1)

    # Average the temperatures and wind speeds across all 3 cities
    # This gives us one national temperature signal instead of 3 separate ones
    df_combined["temperature_avg"] = df_combined[
        [c for c in df_combined.columns if c.startswith("temp_")]
    ].mean(axis=1)

    df_combined["wind_speed_avg"] = df_combined[
        [c for c in df_combined.columns if c.startswith("wind_")]
    ].mean(axis=1)

    # Keep only the averaged columns — the individual city columns did their job
    df_final = df_combined[["temperature_avg", "wind_speed_avg"]]

    print(f"\nWeather data shape: {df_final.shape}")
    print(f"Missing values:\n{df_final.isna().sum()}")

    return df_final


def save_weather(df: pd.DataFrame, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    df_weather = fetch_all_weather()

    print("\nFirst 5 rows:")
    print(df_weather.head())

    save_weather(df_weather, "data/processed/germany_weather.csv")