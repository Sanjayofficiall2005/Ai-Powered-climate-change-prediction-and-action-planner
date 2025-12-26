import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.linear_model import LinearRegression

@dataclass
class ForecastResult:
    model: LinearRegression
    history: pd.DataFrame
    forecast: pd.DataFrame
    mae: float

def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("month_end")
    df["t_index"] = np.arange(len(df))
    df["sin12"] = np.sin(2 * np.pi * df["t_index"] / 12.0)
    df["cos12"] = np.cos(2 * np.pi * df["t_index"] / 12.0)
    return df

def train_and_forecast(monthly_df: pd.DataFrame, horizon_months: int = 12) -> ForecastResult:
    df = monthly_df.dropna(subset=["anomaly"]).copy()
    if len(df) < 36:
        df = monthly_df.copy()
        df["anomaly"] = df["anomaly"].fillna(0.0)

    df = _add_time_features(df)

    # Train/test split
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    X_train = train[["t_index", "sin12", "cos12"]].values
    y_train = train["anomaly"].values
    X_test  = test[["t_index", "sin12", "cos12"]].values
    y_test  = test["anomaly"].values

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_hat = model.predict(X_test)
    mae = float(np.round(np.mean(np.abs(y_test - y_hat)), 3)) if len(test) else np.nan

    # Forecast into the future
    last_index = int(df["t_index"].iloc[-1])
    future_idx = np.arange(last_index + 1, last_index + 1 + horizon_months)
    sin12 = np.sin(2 * np.pi * future_idx / 12.0)
    cos12 = np.cos(2 * np.pi * future_idx / 12.0)
    X_future = np.column_stack([future_idx, sin12, cos12])
    y_future = model.predict(X_future)

    # Build future dates
    last_date = pd.to_datetime(df["month_end"].iloc[-1])
    future_dates = pd.date_range(last_date + pd.offsets.MonthEnd(), periods=horizon_months, freq="M")
    future_months = future_dates.month

    # Map baseline by month
    baseline_map = dict(zip(df["month"], df["baseline"]))
    baselines = [baseline_map.get(int(m), np.nan) for m in future_months]

    forecast = pd.DataFrame({
        "month_end": future_dates,
        "month": future_months,
        "baseline": baselines,
        "pred_anomaly": y_future
    })
    forecast["pred_tavg"] = forecast["baseline"] + forecast["pred_anomaly"]

    return ForecastResult(model=model, history=df, forecast=forecast, mae=mae)