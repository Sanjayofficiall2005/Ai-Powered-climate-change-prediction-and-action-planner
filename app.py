import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.data_fetch import geocode_city, fetch_daily_weather, compute_monthly_anomalies
from src.model import train_and_forecast
from src.actions import UserInputs, summarize_risk, make_plan
import json
from pathlib import Path

st.set_page_config(page_title="Climate Prediction & Action Planner", layout="wide")

st.title("🌍 AI-Powered Climate Change Prediction & Action Planner")
st.caption("Educational demo: forecasts local temperature anomalies & suggests actions you can customize.")

with st.sidebar:
    st.header("1) Location")
    city = st.text_input("City name", value="Chennai")
    if st.button("Lookup City"):
        geo = geocode_city(city)
        if geo:
            st.session_state["geo"] = geo
            st.success(f"Found: {geo['name']}, {geo.get('country','')} (lat={geo['lat']:.3f}, lon={geo['lon']:.3f})")
        else:
            st.warning("Geocoding failed. Try a different city or enter coordinates below.")

    st.write("---")
    st.header("2) Coordinates (optional override)")
    lat = st.number_input("Latitude", value=st.session_state.get("geo", {}).get("lat", 13.0827), format="%.6f")
    lon = st.number_input("Longitude", value=st.session_state.get("geo", {}).get("lon", 80.2707), format="%.6f")

    st.write("---")
    st.header("3) Emission Factors")
    conf_path = Path("config/emission_factors.json")
    if conf_path.exists():
        ef = json.loads(conf_path.read_text())
    else:
        ef = {}
    ef["electricity_kg_per_kwh"] = st.number_input("Electricity (kg CO2e per kWh)", value=float(ef.get("electricity_kg_per_kwh", 0.475)))
    ef["gasoline_kg_per_km"] = st.number_input("Gasoline vehicle (kg CO2e per km)", value=float(ef.get("gasoline_kg_per_km", 0.192)))
    ef["beef_kg_per_serving"] = st.number_input("Beef (kg CO2e per serving)", value=float(ef.get("beef_kg_per_serving", 5.0)))
    ef["rice_kg_per_serving"] = st.number_input("Rice (kg CO2e per serving)", value=float(ef.get("rice_kg_per_serving", 1.2)))
    st.session_state["ef"] = ef

    st.write("---")
    st.header("4) Your Usage (for estimates)")
    ui = UserInputs(
        monthly_kwh = st.number_input("Household electricity (kWh/month)", value=200.0),
        weekly_km_car = st.number_input("Weekly car travel (km)", value=50.0),
        beef_meals_per_week = st.number_input("Beef meals per week", value=2.0),
        rice_meals_per_week = st.number_input("Rice meals per week", value=5.0),
    )
    st.session_state["ui"] = ui

st.subheader("A) Fetch historical data & compute anomalies")
if st.button("Run Analysis"):
    with st.spinner("Fetching data..."):
        daily = fetch_daily_weather(lat, lon, start_year=1990)
        if daily.empty:
            st.error("No daily data available for this location.")
        else:
            st.success(f"Fetched {len(daily)} daily records.")
            monthly = compute_monthly_anomalies(daily)
            st.write("Monthly preview:", monthly.tail())

            # Plot monthly temps and anomalies
            fig1 = plt.figure()
            plt.plot(monthly["month_end"], monthly["tavg"])
            plt.title("Monthly Average Temperature")
            plt.xlabel("Date")
            plt.ylabel("°C")
            st.pyplot(fig1)

            fig2 = plt.figure()
            plt.plot(monthly["month_end"], monthly["anomaly"])
            plt.axhline(0, linestyle="--")
            plt.title("Monthly Temperature Anomaly vs 1991–2020 baseline")
            plt.xlabel("Date")
            plt.ylabel("°C")
            st.pyplot(fig2)

            st.subheader("B) Train seasonal-trend model & forecast")
            result = train_and_forecast(monthly, horizon_months=12)
            st.info(f"Validation MAE (anomaly): {result.mae} °C")
            fc = result.forecast

            fig3 = plt.figure()
            plt.plot(monthly["month_end"], monthly["anomaly"], label="History")
            plt.plot(fc["month_end"], fc["pred_anomaly"], label="Forecast")
            plt.title("Anomaly Forecast (next 12 months)")
            plt.xlabel("Date")
            plt.ylabel("°C")
            plt.legend()
            st.pyplot(fig3)

            st.subheader("C) Action Planner")
            level, score = summarize_risk(fc)
            st.write(f"Predicted heat risk level: **{level.upper()}** (avg of top-3 months anomaly ≈ {score:.2f} °C)")

            plan = make_plan(fc, st.session_state["ef"], st.session_state["ui"])
            plan_df = pd.DataFrame(plan)
            st.dataframe(plan_df)

            st.download_button("Download forecast CSV", data=fc.to_csv(index=False), file_name="forecast.csv")
            st.download_button("Download action plan CSV", data=plan_df.to_csv(index=False), file_name="action_plan.csv")

st.write("---")
st.caption("""
Data sources: Meteostat weather observations; Open‑Meteo Geocoding.
Baseline & anomaly concept informed by NASA/NOAA global methods. Emission factors are editable placeholders.
""")