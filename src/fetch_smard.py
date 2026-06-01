import requests
import pandas as pd
import os
from datetime import datetime, timezone

# ── SMARD filter ID for "Actual Consumption (Grid Load)" ──────────────────────
# SMARD uses numeric filter IDs for different data types.
# 410 = Total grid load for Germany in MWh (Megawatt-hours) — this is what we want.
FILTER_ID = 410
REGION = "DE"          # Germany
RESOLUTION = "hour"    # hourly data (other options: "quarterhour", "day", "week")

def fetch_smard_data(start_year: int, end_year: int) -> pd.DataFrame:
    """
    Pulls hourly electricity demand data from SMARD.de for Germany.
    
    SMARD API requires two steps:
    1. Fetch the index to get valid available timestamps
    2. Use those timestamps to fetch the actual data chunks
    """

    # ── Step 1: Get all available timestamps from the index endpoint
    index_url = (
        f"https://www.smard.de/app/chart_data/"
        f"{FILTER_ID}/{REGION}/index_{RESOLUTION}.json"
    )
    print("Fetching available timestamps from SMARD index...")
    resp = requests.get(index_url, timeout=30)
    resp.raise_for_status()
    all_timestamps = resp.json().get("timestamps", [])

    if not all_timestamps:
        raise ValueError("No timestamps returned from SMARD index endpoint.")

    # Filter timestamps that fall within our desired year range
    start_ms = int(datetime(start_year, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms   = int(datetime(end_year, 12, 31, 23, 59, tzinfo=timezone.utc).timestamp() * 1000)
    relevant_timestamps = [ts for ts in all_timestamps if start_ms <= ts <= end_ms]

    print(f"Found {len(relevant_timestamps)} data chunks to fetch.")

    # ── Step 2: Fetch each chunk using the valid timestamps ───────────────────
    all_data = []

    for ts in relevant_timestamps:
        url = (
            f"https://www.smard.de/app/chart_data/"
            f"{FILTER_ID}/{REGION}/"
            f"{FILTER_ID}_{REGION}_{RESOLUTION}_{ts}.json"
        )
        response = requests.get(url, timeout=30)

        if response.status_code != 200:
            print(f"  Warning: HTTP {response.status_code} for timestamp {ts}, skipping.")
            continue

        series = response.json().get("series", [])
        if not series:
            continue

        df_chunk = pd.DataFrame(series, columns=["timestamp_ms", "load_mw"])
        all_data.append(df_chunk)

    if not all_data:
        raise ValueError("No data was fetched. Check your internet connection or the SMARD API.")

    df = pd.concat(all_data, ignore_index=True)

    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    df = df.drop(columns=["timestamp_ms"])
    df = df.sort_index()

    # Keep only rows within the requested year range
    df = df[
        (df.index >= pd.Timestamp(datetime(start_year, 1, 1), tz="UTC")) &
        (df.index <= pd.Timestamp(datetime(end_year, 12, 31, 23, 59), tz="UTC"))
    ]

    print(f"\nTotal rows fetched: {len(df)}")
    return df


def clean_and_save(df: pd.DataFrame, output_path: str) -> pd.DataFrame:
    """
    Cleans the raw data and saves it.
    
    Two things we fix here:
    1. Missing values (NaN) — SMARD sometimes returns null for an hour
    2. Duplicate timestamps — rare but possible at daylight saving time boundaries
    """

    print(f"\nRaw data shape: {df.shape}")  # shape = (rows, columns)
    print(f"Date range: {df.index.min()} → {df.index.max()}")
    print(f"Missing values: {df['load_mw'].isna().sum()}")

    # Remove duplicate timestamps if any (keep the first occurrence)
    df = df[~df.index.duplicated(keep="first")]

    # ── Handle missing hours ───────────────────────────────────────────────────
    # First we create a "perfect" hourly index — every single hour in the range
    # Then we reindex our data against it, which exposes any gaps as NaN
    full_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h",           # "h" means hourly
        tz="UTC"
    )
    df = df.reindex(full_index)

    # Forward fill: if hour 03:00 is missing, copy the value from 02:00
    # This is a simple but reasonable fix for 1-2 missing hours
    missing_after_reindex = df["load_mw"].isna().sum()
    df["load_mw"] = df["load_mw"].ffill()

    print(f"Gaps filled with forward-fill: {missing_after_reindex}")
    print(f"Final data shape: {df.shape}")

    # Save to CSV in the data/processed folder
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path)
    print(f"\nSaved to {output_path}")

    return df


if __name__ == "__main__":
    # Fetch 4 years of data — enough for the model to learn yearly seasonality
    df_raw = fetch_smard_data(start_year=2019, end_year=2024)

    # Clean and save
    df_clean = clean_and_save(df_raw, output_path="data/processed/germany_load.csv")

    # Quick sanity check — print the first few rows
    print("\nFirst 5 rows:")
    print(df_clean.head())