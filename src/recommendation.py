import pandas as pd
import numpy as np


def generate_recommendation(df_forecast: pd.DataFrame) -> dict:
    """
    Analyzes the 7-day forecast and generates actionable business insights.
    Finds the optimal 12-hour window for industrial load scheduling.
    """
    df = df_forecast.copy()
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Berlin")

    # Find 12-hour window with lowest average demand
    window_size = 12
    best_start  = None
    best_avg    = float("inf")

    for i in range(len(df) - window_size):
        window_avg = df["load_mw"].iloc[i:i + window_size].mean()
        if window_avg < best_avg:
            best_avg   = window_avg
            best_start = i

    best_window     = df.iloc[best_start:best_start + window_size]
    window_start_ts = best_window.index[0]
    window_end_ts   = best_window.index[-1]

    # Find peak demand hour
    peak_idx = df["load_mw"].idxmax()
    peak_mw  = df["load_mw"].max()

    # Find lowest single hour
    trough_idx = df["load_mw"].idxmin()
    trough_mw  = df["load_mw"].min()

    # Format timestamps nicely
    def fmt(ts):
        return ts.strftime("%A %d %b, %H:%M")

    return {
        "window_start":    window_start_ts,
        "window_end":      window_end_ts,
        "window_avg_mw":   best_avg,
        "window_start_fmt": fmt(window_start_ts),
        "window_end_fmt":   fmt(window_end_ts),
        "peak_ts":         peak_idx,
        "peak_mw":         peak_mw,
        "peak_fmt":        fmt(peak_idx),
        "trough_ts":       trough_idx,
        "trough_mw":       trough_mw,
        "trough_fmt":      fmt(trough_idx),
    }