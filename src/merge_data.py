import pandas as pd
import os

def load_and_merge():

    print("Loading energy data...")
    df_energy = pd.read_csv(
        "data/processed/germany_load.csv",
        index_col=0,
        parse_dates=True
    )

    print("Loading weather data...")
    df_weather = pd.read_csv(
        "data/processed/germany_weather.csv",
        index_col=0,
        parse_dates=True
    )

    print(f"\nEnergy shape before merge:  {df_energy.shape}")
    print(f"Weather shape before merge: {df_weather.shape}")

    # ── The merge 
    # how="inner" means: only keep timestamps that exist in BOTH dataframes
    # Think of it as the overlap of two circles in a Venn diagram
    df_merged = df_energy.join(df_weather, how="inner")

    print(f"\nMerged shape: {df_merged.shape}")
    print(f"Columns: {list(df_merged.columns)}")
    print(f"\nDate range: {df_merged.index.min()} → {df_merged.index.max()}")
    print(f"Missing values after merge:\n{df_merged.isna().sum()}")

    # ── Final check: is the time index perfectly hourly? 
    # We calculate the difference between consecutive timestamps
    # If everything is clean, every gap should be exactly 1 hour
    time_diffs = df_merged.index.to_series().diff().dropna()
    expected_diff = pd.Timedelta("1h")
    irregular = time_diffs[time_diffs != expected_diff]

    if len(irregular) == 0:
        print("\n Time index is perfectly hourly. No gaps.")
    else:
        print(f"\n Found {len(irregular)} irregular time gaps:")
        print(irregular.head(10))  # show first 10 so we can investigate

    return df_merged


def save_merged(df: pd.DataFrame, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path)
    print(f"\nSaved merged dataset to {output_path}")


if __name__ == "__main__":
    df = load_and_merge()

    print("\nFirst 5 rows of merged data:")
    print(df.head())

    save_merged(df, "data/processed/germany_merged.csv")