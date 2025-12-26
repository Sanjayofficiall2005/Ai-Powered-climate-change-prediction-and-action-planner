import datetime as dt
import pandas as pd
import numpy as np
import requests
from meteostat import Daily, Point

def geocode_city(name: str):
    """Use Open-Meteo geocoding (no API key) to get lat, lon, timezone."""
    url = "https://geocoding-api.open-meteo.com/v1/search"
    try:
        r = requests.get(url, params={"name": name, "count": 1})
        r.raise_for_status()
        data = r.json()
        if data.get("results"):
            res = data["results"][0]
            return {
                "name": res.get("name"),
                "lat": res.get("latitude"),
                "lon": res.get("longitude"),
                "country": res.get("country"),
                "timezone": res.get("timezone", "UTC")
            }
    except Exception:
        pass
    return None

def fetch_daily_weather(lat: float, lon: float, start_year: int = 1990):
    """Fetch daily data from Meteostat for tavg/tmin/tmax and compute average."""
    start = dt.datetime(start_year, 1, 1)
    end = dt.datetime.now()
    point = Point(lat, lon)
    df = Daily(point, start, end).fetch()
    # Ensure we have an average temperature column
    if "tavg" not in df.columns or df["tavg"].isna().all():
        if "tmin" in df.columns and "tmax" in df.columns:
            df["tavg"] = (df["tmin"] + df["tmax"]) / 2.0
        else:
            df["tavg"] = np.nan
    df = df[["tavg"]].copy()
    df = df.dropna().reset_index().rename(columns={"time": "date"})
    return df

def compute_monthly_anomalies(daily_df: pd.DataFrame):
    """
    Aggregate to monthly means, then compute anomalies vs 1991–2020 baseline (per calendar month).
    Returns monthly df with columns: month_end, tavg, month, year, baseline, anomaly.
    """
    if daily_df.empty:
        return pd.DataFrame()

    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df["year"] = daily_df["date"].dt.year
    daily_df["month"] = daily_df["date"].dt.month

    monthly = (
        daily_df.groupby([daily_df["date"].dt.to_period("M")])["tavg"]
        .mean()
        .to_timestamp(how="end")
        .reset_index()
        .rename(columns={"date":"month_end"})
    )
    monthly["year"] = monthly["month_end"].dt.year
    monthly["month"] = monthly["month_end"].dt.month

    # Baseline 1991–2020 per month
    base_mask = (monthly["year"] >= 1991) & (monthly["year"] <= 2020)
    baseline = (
        monthly.loc[base_mask]
        .groupby("month")["tavg"]
        .mean()
        .rename("baseline")
        .reset_index()
    )
    out = monthly.merge(baseline, on="month", how="left")
    out["anomaly"] = out["tavg"] - out["baseline"]
    return out