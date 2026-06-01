import pandas as pd
import numpy as np
import holidays
import os

def load_data() -> pd.DataFrame:
    df = pd.read_csv(
        "data/processed/germany_merged.csv",
        index_col=0,
        parse_dates=True
    )
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    # Lag features — past values of demand at key intervals
    # These are the most important features for the model
    # t-24: same hour yesterday
    # t-48: same hour two days ago
    # t-144: same hour 6 days ago
    # t-168: same hour last week — typically the strongest predictor
    for lag in [24, 48, 144, 168]:
        df[f"lag_{lag}h"] = df["load_mw"].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    # Rolling means capture recent momentum
    # e.g. average demand over last 24 hours, last 7 days
    df["rolling_mean_24h"]  = df["load_mw"].shift(1).rolling(24).mean()
    df["rolling_mean_168h"] = df["load_mw"].shift(1).rolling(168).mean()
    df["rolling_std_24h"]   = df["load_mw"].shift(1).rolling(24).std()
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    # Raw calendar extractions
    df["hour"]       = df.index.hour
    df["dayofweek"]  = df.index.dayofweek   # 0=Monday, 6=Sunday
    df["month"]      = df.index.month
    df["year"]       = df.index.year
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    # Cyclical encoding — converts hour and day-of-year into sine/cosine pairs
    # Why? Because hour 23 and hour 0 are actually close in time,
    # but numerically 23 and 0 look far apart. Sine/cosine wraps them correctly.
    day_of_year = df.index.day_of_year
    df["hour_sin"]       = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]       = np.cos(2 * np.pi * df["hour"] / 24)
    df["doy_sin"]        = np.sin(2 * np.pi * day_of_year / 365)
    df["doy_cos"]        = np.cos(2 * np.pi * day_of_year / 365)
    df["dayofweek_sin"]  = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dayofweek_cos"]  = np.cos(2 * np.pi * df["dayofweek"] / 7)

    return df


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    de_holidays = holidays.Germany(years=range(2019, 2026))

    # Convert index to local date objects for comparison
    local_dates = df.index.tz_convert("Europe/Berlin")
    date_only   = [d.date() for d in local_dates]

    # Public holiday flag
    df["is_holiday"] = [int(d in de_holidays) for d in date_only]

    # Bridge day — Monday or Friday sandwiched next to a public holiday
    # e.g. if Thursday is a holiday, Friday becomes a bridge day
    def is_bridge(d):
        try:
            if d.weekday() == 0:  # Monday — check if Tuesday is holiday
                return int((d.replace(day=d.day + 1)) in de_holidays)
            if d.weekday() == 4:  # Friday — check if Thursday is holiday
                return int((d.replace(day=d.day - 1)) in de_holidays)
        except ValueError:
            return 0
        return 0

    df["is_bridge_day"] = [is_bridge(d) for d in date_only]

    # Proximity to Christmas — captures industrial ramp-down in late December
    # Value is 0 on Christmas day, increases as you move away from it
    def days_until_christmas(d):
        christmas = d.replace(month=12, day=25)
        if d > christmas:
            christmas = christmas.replace(year=d.year + 1)
        return (christmas - d).days

    df["days_until_christmas"] = [days_until_christmas(d) for d in date_only]
    # Cap at 30 — beyond 30 days out, christmas has no demand effect
    df["days_until_christmas"] = df["days_until_christmas"].clip(upper=30)

    # Days since new year — captures post-holiday industrial ramp-up in January
    def days_since_new_year(d):
        new_year = d.replace(month=1, day=1)
        return (d - new_year).days

    df["days_since_new_year"] = [days_since_new_year(d) for d in date_only]
    # Cap at 30 — effect fades after first month
    df["days_since_new_year"] = df["days_since_new_year"].clip(upper=30)

    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    # Heating Degree Days (HDD) — linearizes the temperature-demand relationship
    # Base temperature 15°C: below this people start heating
    # HDD = how many degrees below 15°C the temperature is
    # If temp is 20°C (warm), HDD = 0 (no heating needed)
    # If temp is 5°C (cold), HDD = 10 (significant heating needed)
    BASE_TEMP = 15.0
    df["hdd"] = (BASE_TEMP - df["temperature_avg"]).clip(lower=0)

    # Keep raw temperature too — useful for capturing cooling demand in summer
    # (air conditioning effect on the right tail of the scatter plot)
    df["temp_sq"] = df["temperature_avg"] ** 2  # squared term captures the U-shape

    return df


def add_covid_flag(df: pd.DataFrame) -> pd.DataFrame:
    # Binary flag isolating the structural break during covid lockdowns
    # Germany's first lockdown: March 16 2020 to June 15 2020
    df["is_covid"] = (
        (df.index >= "2020-03-16") &
        (df.index <= "2020-06-15")
    ).astype(int)
    return df


def add_trend_feature(df: pd.DataFrame) -> pd.DataFrame:
    # Simple integer counter: 0, 1, 2, 3...
    # Gives the model a sense of long-term direction
    # Captures the gradual demand decline from 2019 to 2024
    df["time_index"] = np.arange(len(df))
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    print("Adding lag features...")
    df = add_lag_features(df)

    print("Adding rolling features...")
    df = add_rolling_features(df)

    print("Adding calendar features...")
    df = add_calendar_features(df)

    print("Adding holiday features...")
    df = add_holiday_features(df)

    print("Adding weather features...")
    df = add_weather_features(df)

    print("Adding covid flag...")
    df = add_covid_flag(df)

    print("Adding trend feature...")
    df = add_trend_feature(df)

    # Drop rows with NaN — lag features create NaN for the first 168 rows
    # (can't compute lag_168h for the first 168 hours — no history exists yet)
    rows_before = len(df)
    df = df.dropna()
    print(f"\nDropped {rows_before - len(df)} rows due to NaN from lag creation")
    print(f"Final shape: {df.shape}")

    return df


if __name__ == "__main__":
    df = load_data()
    df = build_features(df)

    print("\nAll features:")
    print(list(df.columns))

    print("\nFirst row sample:")
    print(df.iloc[0])

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/germany_features.csv")
    print("\nSaved to data/processed/germany_features.csv")

    # Deployment version — only lag_168h, no short lags, no recent rolling features
    # Safe for 7-day batch inference without autoregressive loop
    drop_cols = ["lag_24h", "lag_48h", "lag_144h", "rolling_mean_24h", "rolling_std_24h"]
    
    df_deploy = df.drop(columns=drop_cols)
    df_deploy.to_csv("data/processed/germany_features_deployment.csv")
    print(f"Saved deployment dataset. Shape: {df_deploy.shape}")