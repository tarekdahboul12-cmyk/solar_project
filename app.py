import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # hides a harmless Windows warning about CPU cores

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Lebanon Solar Assistant", page_icon="☀️", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))

# the 22 towns of the training data (name shown in the app: latitude, longitude)
TOWNS = {
    "Beirut": (33.896, 35.478), "Beirut airport": (33.834, 35.496), "Port of Beirut": (33.903, 35.525),
    "Tripoli": (34.437, 35.835), "Port of Tripoli": (34.451, 35.828), "Rene Mouawad airport": (34.591, 36.011),
    "Saida": (33.556, 35.395), "Tyre": (33.272, 35.196), "Nabatieh": (33.284, 35.49),
    "Zahle": (33.848, 35.903), "Baalbek": (34.01, 36.212), "Anjar": (33.739, 35.93), "Bekaa": (33.675, 35.833),
    "Bcharre": (34.252, 36.042), "Halba": (34.544, 36.078), "Jbeil (mountains)": (34.127, 35.822),
    "Batroun": (34.255, 35.659), "Faraya": (34.026, 35.838), "Mount Lebanon": (33.737, 35.6),
    "Chehime": (33.624, 35.484), "Debbieh": (33.666, 35.487), "Daraya": (33.64, 35.506),
}
GEO = ["sun_elev", "sin_elev", "hour_sin", "hour_cos", "doy_sin", "doy_cos", "lat", "lon", "elevation"]
NIGHT = list(range(0, 7)) + list(range(18, 24))      # hours without sun (same as when Model D was built)


# ---------------- load the 4 models ----------------
@st.cache_resource
def load_models():
    load = lambda f: joblib.load(os.path.join(HERE, f))
    profile = pd.read_csv(os.path.join(HERE, "consumption", "household_profile.csv"), index_col=0)
    return (load("solar_model_A.joblib"), load("solar_model.joblib"),
            load("consumption_model_C.joblib"), load("generator_model_D.joblib"), profile.values)


A, B, C, D, PROFILE = load_models()
WEATHER_VARS = [f for f in A["features"] if f not in GEO]     # the weather inputs of Model A
TILT = B["tilt"]


# ---------------- helpers ----------------
@st.cache_data(ttl=3600)
def get_forecast(lat, lon, tilt, weather_vars):
    """Hourly weather forecast (UTC) from Open-Meteo, plus its own radiation forecast for comparison."""
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": lat, "longitude": lon, "timezone": "GMT", "forecast_days": 3,
        "hourly": ",".join(list(weather_vars) + ["global_tilted_irradiance"]),
        "tilt": tilt, "azimuth": 0})
    r.raise_for_status()
    js = r.json()
    fc = pd.DataFrame(js["hourly"])
    fc["time_h"] = pd.to_datetime(fc["time"]).dt.tz_localize("UTC")
    # Open-Meteo radiation = average of the PREVIOUS hour, so the next row best matches hh:09
    fc["G_pro"] = fc["global_tilted_irradiance"].shift(-1)
    return fc.drop(columns=["time", "global_tilted_irradiance"]), js["elevation"]


def sun_features(t, lat, lon):
    """Position of the sun + hour and season as circles (same formulas as in the notebook)."""
    solar_hour = (t.dt.hour + t.dt.minute / 60 + lon / 15) % 24
    doy = t.dt.dayofyear
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    hour_angle = np.radians(15 * (solar_hour - 12))
    lat_r = np.radians(lat)
    sun_elev = np.degrees(np.arcsin(np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(hour_angle)))
    return pd.DataFrame({
        "sun_elev": sun_elev, "sin_elev": np.sin(np.radians(np.clip(sun_elev, 0, None))),
        "hour_sin": np.sin(2 * np.pi * solar_hour / 24), "hour_cos": np.cos(2 * np.pi * solar_hour / 24),
        "doy_sin": np.sin(2 * np.pi * doy / 365), "doy_cos": np.cos(2 * np.pi * doy / 365)}, index=t.index)


def run(bundle, X):
    """Scale the features like in training, then predict."""
    return bundle["model"].predict((X[bundle["features"]].values - bundle["mu"]) / bundle["sd"])


def consumption_forecast(date, daily_kwh):
    """Model C. A new user has no meter history, so we feed it the typical week of the training house
    (same hour yesterday, 2 days ago, last week...), then scale the result to the user's own daily use."""
    ts = pd.Timestamp(date)
    dow, doy, h = ts.dayofweek, ts.dayofyear, np.arange(24)
    X = pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "dayofweek": dow, "is_weekend": int(dow >= 5),
        "doy_sin": np.sin(2 * np.pi * doy / 365), "doy_cos": np.cos(2 * np.pi * doy / 365),
        "lag_24": PROFILE[(dow - 1) % 7], "lag_48": PROFILE[(dow - 2) % 7], "lag_168": PROFILE[dow],
        "mean_prev_day": PROFILE[(dow - 1) % 7].mean(), "mean_prev_week": PROFILE.mean()})
    factor = daily_kwh / PROFILE.sum(axis=1).mean()        # user's house vs the training house
    return np.clip(run(C, X), 0, None) * factor, factor


def simulate_battery(solar, use, battery, start):
    """Hour by hour from midnight. Returns generator kWh, battery level (%) and the generator hours."""
    soc, gen, levels, gen_hours = start, 0.0, [], []
    for hour in range(24):
        net = solar[hour] - use[hour]
        soc += min(max(net, 0), battery - soc)             # extra sun charges the battery
        need = max(-net, 0)
        take = min(need, soc)                              # the battery covers what it can
        soc -= take
        if need - take > 1e-6:                             # the rest needs the generator
            gen += need - take
            gen_hours.append(hour)
        levels.append(100 * soc / battery if battery > 0 else 0)
    return gen, levels, gen_hours


# ---------------- sidebar: the user's house ----------------
with st.sidebar:
    st.header("Your house")
    place = st.selectbox("Your area", list(TOWNS) + ["Other (enter coordinates)"])
    if place.startswith("Other"):
        lat = st.number_input("Latitude", 33.0, 34.8, 33.89, step=0.01)
        lon = st.number_input("Longitude", 35.0, 36.7, 35.50, step=0.01)
    else:
        lat, lon = TOWNS[place]
    n_panels = st.number_input("Number of panels", 1, 200, 10)
    panel_w = st.number_input("Panel power (W), written on the panel label", 100, 800, 550, step=5)
    system_kw = n_panels * panel_w / 1000
    st.write(f"Your system: **{system_kw:.2f} kW**")
    battery = st.number_input("Battery size (kWh)", 1.0, 50.0, 10.0, step=0.5)
    battery_pct = st.slider("Battery level at midnight (%)", 0, 100, 50)
    daily_kwh = st.number_input("Your usual daily consumption (kWh)", 3.0, 60.0, 15.0, step=1.0,
                                help="From your generator or EDL bill: monthly kWh / 30.")
    day = st.radio("Day", ["Today", "Tomorrow"], index=1, horizontal=True)
    perf = st.slider("Your system's real performance (%)", 50, 100, 100,
                     help="Dust, shade or a bad angle make real systems produce less.")

# ---------------- run the 4 models ----------------
try:
    fc, elevation = get_forecast(lat, lon, TILT, tuple(WEATHER_VARS))
except Exception as e:
    st.error(f"Could not get the weather forecast right now. Try again later. ({e})")
    st.stop()

target = (pd.Timestamp.now(tz="Asia/Beirut") + pd.Timedelta(days=1 if day == "Tomorrow" else 0)).date()
t_geo = fc["time_h"] + pd.Timedelta(minutes=9)            # PVGIS sun data was at hh:09
fc = pd.concat([fc, sun_features(t_geo, lat, lon)], axis=1)
fc["lat"], fc["lon"], fc["elevation"] = lat, lon, elevation
fc["local"] = t_geo.dt.tz_convert("Asia/Beirut")
fc = fc[fc["local"].dt.date == target].dropna(subset=WEATHER_VARS).reset_index(drop=True)
if fc.empty:
    st.error("No forecast available for this day.")
    st.stop()
hours = fc["local"].dt.hour.values

# Model A: weather -> sun strength G
fc["G_ours"] = np.where(fc["sun_elev"] > 0, np.clip(run(A, fc), 0, None), 0)

# Model B: sun strength -> panel power (kW)
def panel_kw(G):
    X = fc.copy()
    X["G"], X["T2m"], X["WS10m"] = G, fc["temperature_2m"], fc["wind_speed_10m"] / 3.6   # km/h -> m/s
    kw = np.clip(run(B, X), 0, 1) * system_kw * perf / 100
    return np.where(fc["sun_elev"] > 0, kw, 0)

solar = np.zeros(24)
solar[hours] = panel_kw(fc["G_ours"])                      # our pipeline: Model A -> Model B
solar_pro = np.zeros(24)
solar_pro[hours] = panel_kw(fc["G_pro"].fillna(0))         # professional radiation forecast -> Model B

# Model C: household consumption per hour
use, house_factor = consumption_forecast(target, daily_kwh)

# Model D: generator risk
start = battery * battery_pct / 100
gen_kwh, levels, gen_hours = simulate_battery(solar, use, battery, start)
month = pd.Timestamp(target).month
XD = pd.DataFrame([{
    "panels_kw": system_kw, "battery_kwh": battery, "battery_start_kwh": start,
    "house_factor": np.clip(house_factor, 0.3, 1.0),       # keep inside the range seen in training
    "pred_solar_kwh": solar.sum(), "pred_use_kwh": use.sum(), "pred_night_use_kwh": use[NIGHT].sum(),
    "pred_balance_kwh": solar.sum() + start - use.sum(), "pred_generator_kwh": gen_kwh,
    "month_sin": np.sin(2 * np.pi * month / 12), "month_cos": np.cos(2 * np.pi * month / 12)}])
prob = D["model"].predict_proba((XD[D["features"]].values - D["mu"]) / D["sd"])[0, 1]
need_generator = prob >= D["threshold"]

# ---------------- page ----------------
st.title("☀️ Lebanon Solar Assistant")
st.write(f"Forecast for **{target}** in **{place}**. Set up your house on the left.")
tab1, tab2, tab3 = st.tabs(["☀️ Solar forecast", "⚡ Generator risk", "🔌 Appliance planner"])

with tab1:
    best = int(pd.Series(solar).rolling(3).sum().shift(-2).idxmax())
    c1, c2, c3 = st.columns(3)
    c1.metric("Solar energy (our models A → B)", f"{solar.sum():.1f} kWh")
    c2.metric("With Open-Meteo's radiation forecast", f"{solar_pro.sum():.1f} kWh")
    c3.metric("Best 3 hours", f"{best}:00 – {best + 3}:00")
    st.line_chart(pd.DataFrame({"Our models (A → B)": solar, "Open-Meteo radiation → Model B": solar_pro},
                               index=pd.Index(range(24), name="hour")))
    st.caption("Model A predicts the sun from clouds, humidity and pressure only. "
               "The second line uses the professional radiation forecast of Open-Meteo, for comparison.")

with tab2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Chance you need the generator", f"{100 * prob:.0f}%")
    c2.metric("House consumption (Model C)", f"{use.sum():.1f} kWh")
    c3.metric("Battery at midnight tonight", f"{levels[-1]:.0f}%")
    if need_generator:
        msg = "⚠️ High risk: prepare the generator."
        if gen_hours:
            msg += " The battery is expected to run out around " + f"{gen_hours[0]}:00."
        st.warning(msg)
    else:
        st.success("✅ Low risk: your solar and battery should cover the day.")
    st.write("**Sun vs house use (kW)**")
    st.bar_chart(pd.DataFrame({"Solar": solar, "House use": use}, index=pd.Index(range(24), name="hour")))
    st.write("**Expected battery level (%)**")
    st.line_chart(pd.DataFrame({"Battery %": levels}, index=pd.Index(range(24), name="hour")))
    if not (2 <= system_kw <= 10 and 2.5 <= battery <= 20 and 0.3 <= house_factor <= 1.0):
        st.caption("Note: your house is outside the range Model D was trained on "
                   "(2-10 kW panels, 2.5-20 kWh battery, about 8-26 kWh per day), so the risk is less reliable.")

with tab3:
    st.subheader("Your appliances")
    st.write("Add the heavy appliances you want to run. They are added on top of your normal consumption.")
    appliances = st.data_editor(pd.DataFrame({
        "Appliance": ["Washing machine", "Water heater", "Dishwasher", "Iron"],
        "Power (kW)": [2.0, 1.5, 1.8, 1.2], "Hours": [2, 3, 1, 1]}),
        num_rows="dynamic", key="appliances").dropna()

    load = use.copy()
    plan = []
    for _, a in appliances.sort_values("Power (kW)", ascending=False).iterrows():
        p, h = float(a["Power (kW)"]), int(a["Hours"])
        best_s, best_score = 0, -np.inf
        for s in range(0, 24 - h + 1):                     # try every start hour
            surplus = solar[s:s + h] - load[s:s + h]       # sun left after what is already running
            score = np.minimum(np.clip(surplus, 0, None), p).sum() + 0.001 * surplus.sum()
            if score > best_score:
                best_s, best_score = s, score
        load[best_s:best_s + h] += p
        plan.append({"Appliance": a["Appliance"], "Start": f"{best_s}:00", "End": f"{best_s + h}:00",
                     "Sun covers": f"{100 * best_score / (p * h):.0f}%"})
    st.dataframe(pd.DataFrame(plan).set_index("Appliance"))

    gen2, levels2, gen_hours2 = simulate_battery(solar, load, battery, start)
    m1, m2 = st.columns(2)
    m1.metric("Battery at midnight with this plan", f"{levels2[-1]:.0f}%")
    m2.metric("Generator hours with this plan", f"{len(gen_hours2)} h")
    if gen_hours2:
        st.warning("Generator needed at: " + ", ".join(f"{t}:00" for t in gen_hours2))
    else:
        st.success("No generator needed with this plan.")
    st.bar_chart(pd.DataFrame({"Solar": solar, "House use + appliances": load},
                              index=pd.Index(range(24), name="hour")))

st.caption("Estimates from 4 machine learning models: A (weather → sun), B (sun → panel power), "
           "C (household consumption, trained on a French house and scaled to yours) and D (generator risk). "
           "Real results depend on your panels, shading, dust and habits.")