from dataclasses import dataclass
import pandas as pd

@dataclass
class UserInputs:
    monthly_kwh: float = 200.0      # household electricity
    weekly_km_car: float = 50.0     # driving
    beef_meals_per_week: float = 2.0
    rice_meals_per_week: float = 5.0

def summarize_risk(forecast_df: pd.DataFrame):
    """Return a simple heat risk level based on predicted anomalies in hottest months."""
    if forecast_df.empty or forecast_df["pred_anomaly"].isna().all():
        return "unknown", 0.0
    top = forecast_df.nlargest(3, "pred_anomaly")
    score = top["pred_anomaly"].mean()
    if score >= 1.0:
        level = "high"
    elif score >= 0.5:
        level = "moderate"
    else:
        level = "low"
    return level, score

def make_plan(forecast_df: pd.DataFrame, ef: dict, ui: UserInputs):
    """Return list of suggested actions with rough annual CO2e savings estimates (kg)."""
    actions = []

    # Electricity: LED retrofit (10 bulbs) vs old 60W; 3 h/day usage assumption
    led_kwh = 0.051 * 10 * 3 * 365  # (60W-9W)=51W=0.051kW * bulbs * hours/day * days/year
    led_sav = led_kwh * ef.get("electricity_kg_per_kwh", 0.4)
    actions.append({
        "category": "Electricity",
        "action": "Replace 10 incandescent bulbs with LEDs",
        "annual_kwh_saved": round(led_kwh, 1),
        "annual_kg_co2e": round(led_sav, 1)
    })

    # AC setpoint: +1°C during summer months (~4% saving per °C is a common rule-of-thumb)
    ac_pct = 0.04
    summer_fraction = 0.4
    ac_kwh = ui.monthly_kwh * ac_pct * 12 * summer_fraction
    ac_sav = ac_kwh * ef.get("electricity_kg_per_kwh", 0.4)
    actions.append({
        "category": "Electricity",
        "action": "Increase AC setpoint by +1°C in summer",
        "annual_kwh_saved": round(ac_kwh, 1),
        "annual_kg_co2e": round(ac_sav, 1)
    })

    # Transport: replace 50% of weekly km by public transit / cycling
    car_km = ui.weekly_km_car * 52 * 0.5
    car_sav = car_km * ef.get("gasoline_kg_per_km", 0.18)
    actions.append({
        "category": "Transport",
        "action": "Shift 50% of weekly car km to transit/walking/cycling",
        "annual_km_avoided": int(car_km),
        "annual_kg_co2e": round(car_sav, 1)
    })

    # Diet: swap 1 beef meal/week with plant-based
    beef_swap = 1 * 52 * ef.get("beef_kg_per_serving", 5.0)
    actions.append({
        "category": "Food",
        "action": "Swap 1 beef meal/week with plant-based",
        "annual_kg_co2e": round(beef_swap, 1)
    })

    # Diet: low-methane rice alternative 1 meal/week
    rice_swap = 1 * 52 * ef.get("rice_kg_per_serving", 1.2) * 0.5  # assume 50% reduction
    actions.append({
        "category": "Food",
        "action": "Use low-methane rice variety / alternative 1 meal/week",
        "annual_kg_co2e": round(rice_swap, 1)
    })

    # Rank by CO2e impact
    actions = sorted(actions, key=lambda x: x.get("annual_kg_co2e", 0), reverse=True)
    return actions