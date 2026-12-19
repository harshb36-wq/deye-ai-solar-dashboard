import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor

st.set_page_config(
    page_title="Deye AI Solar Dashboard",
    page_icon="☀️",
    layout="wide",
)


def classify_season(month: int) -> str:
  if month in (3, 4, 5, 6):
    return "Summer / Pre-Monsoon"
  if month in (7, 8, 9, 10):
    return "Monsoon / Post-Monsoon"
  return "Winter"


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def generate_synthetic_deye_data(
    capacity_kwp: float = 5.0,
    days: int = 90,
    soiling_drift: float = 0.86,
    seed: int = 42,
) -> pd.DataFrame:
  rng = np.random.default_rng(seed)
  end_ts = pd.Timestamp.now().floor("15min")
  start_ts = end_ts - pd.Timedelta(days=days)
  idx = pd.date_range(start_ts, end_ts, freq="15min")

  hour = idx.hour + idx.minute / 60.0
  doy = idx.dayofyear.to_numpy()
  month = idx.month.to_numpy()

  # Seasonal daylight & clear-sky shape (tuned for ~22.5°N)
  seasonal_amp = 0.82 + 0.18 * np.cos(2 * np.pi * (doy - 172) / 365.0)
  daylight_curve = np.exp(-0.5 * ((hour - 12.25) / 2.65) ** 2)
  daylight_curve = np.where((hour >= 5.5) & (hour <= 18.5), daylight_curve, 0.0)

  cloud_factor = np.clip(
      rng.normal(loc=0.92, scale=0.14, size=len(idx)),
      0.15,
      1.05,
  )
  irradiance_wm2 = np.clip(
      950.0 * seasonal_amp * daylight_curve * cloud_factor, 0.0, 1100.0
  )
  temp_c = np.round(
      22.0
      + 8.0 * np.cos(2 * np.pi * (doy - 135) / 365.0)
      - 6.5 * np.cos(2 * np.pi * (hour - 14.5) / 24.0)
      + rng.normal(0, 1.2, size=len(idx)),
      1,
  )

  # Gradual soiling over the last 25% of the dataset
  progress = np.linspace(0.0, 1.0, len(idx))
  soiling_multiplier = np.where(
      progress > 0.75,
      1.0 - (1.0 - soiling_drift) * ((progress - 0.75) / 0.25),
      1.0,
  )
  temp_derate = np.clip(1.0 - 0.004 * np.maximum(temp_c - 25.0, 0.0), 0.75, 1.05)

  pv_kw = np.round(
      np.clip(
          capacity_kwp
          * (irradiance_wm2 / 1000.0)
          * temp_derate
          * soiling_multiplier,
          0.0,
          capacity_kwp * 1.05,
      ),
      3,
  )
  energy_kwh = np.round(pv_kw * 0.25, 4)

  df = pd.DataFrame({
      "timestamp": idx,
      "pv_kw": pv_kw,
      "energy_kwh": energy_kwh,
      "irradiance_wm2": np.round(irradiance_wm2, 1),
      "temp_c": temp_c,
      "season": [classify_season(int(m)) for m in month],
  })
  return df.astype({
      "pv_kw": "float32",
      "energy_kwh": "float32",
      "irradiance_wm2": "float32",
      "temp_c": "float32",
  })


@st.cache_data(ttl=1800, max_entries=16, show_spinner=False)
def fetch_open_meteo_solar(
    lat: float, lon: float, past_days: int = 7, forecast_days: int = 2
) -> pd.DataFrame:
  url = "https://api.open-meteo.com/v1/forecast"
  params = {
      "latitude": lat,
      "longitude": lon,
      "hourly": (
          "shortwave_radiation,direct_radiation,diffuse_radiation,temperature_2m,cloud_cover"
      ),
      "past_days": past_days,
      "forecast_days": forecast_days,
      "timezone": "auto",
  }
  resp = requests.get(url, params=params, timeout=15)
  resp.raise_for_status()
  hourly = resp.json().get("hourly", {})
  if not hourly or "time" not in hourly:
    return pd.DataFrame()

  wdf = pd.DataFrame({
      "timestamp": pd.to_datetime(hourly["time"]),
      "irradiance_wm2": pd.to_numeric(
          hourly.get("shortwave_radiation"), errors="coerce"
      ),
      "temp_c": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
      "cloud_cover_pct": pd.to_numeric(
          hourly.get("cloud_cover"), errors="coerce"
      ),
  }).dropna(subset=["timestamp"])
  return wdf


def normalize_uploaded_csv(file) -> pd.DataFrame:
  raw = pd.read_csv(file)
  cols = {c.lower().strip(): c for c in raw.columns}

  ts_col = next((cols[k] for k in cols if "time" in k or "date" in k), None)
  kw_col = next(
      (cols[k] for k in cols if "kw" in k or "pv" in k or "power" in k), None
  )
  irr_col = next(
      (cols[k] for k in cols if "irr" in k or "rad" in k or "wm2" in k), None
  )
  temp_col = next((cols[k] for k in cols if "temp" in k), None)

  if not ts_col or not kw_col:
    raise ValueError(
        "CSV must include a timestamp/date column and a PV power (kW) column."
    )

  df = pd.DataFrame()
  df["timestamp"] = pd.to_datetime(raw[ts_col], errors="coerce")
  df["pv_kw"] = pd.to_numeric(raw[kw_col], errors="coerce")

  if irr_col:
    df["irradiance_wm2"] = pd.to_numeric(raw[irr_col], errors="coerce").fillna(
        0.0
    )
  else:
    hr = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["irradiance_wm2"] = np.where(
        (hr >= 6) & (hr <= 18),
        np.clip(df["pv_kw"] * 180.0, 0.0, 1050.0),
        0.0,
    )

  if temp_col:
    df["temp_c"] = pd.to_numeric(raw[temp_col], errors="coerce").fillna(25.0)
  else:
    df["temp_c"] = 25.0

  df = (
      df.dropna(subset=["timestamp", "pv_kw"])
      .sort_values("timestamp")
      .drop_duplicates("timestamp")
  )
  dt_hours = (
      df["timestamp"]
      .diff()
      .dt.total_seconds()
      .div(3600.0)
      .fillna(0.25)
      .clip(0.05, 3.0)
  )
  df["energy_kwh"] = df["pv_kw"] * dt_hours
  df["season"] = df["timestamp"].dt.month.apply(
      lambda m: classify_season(int(m))
  )
  return df.reset_index(drop=True)


def add_features_and_predict(
    df: pd.DataFrame, capacity_kwp: float
) -> pd.DataFrame:
  out = df.copy()
  out["hour"] = (
      out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60.0
  ).astype("float32")
  out["day_of_year"] = out["timestamp"].dt.dayofyear.astype("int16")
  out["month"] = out["timestamp"].dt.month.astype("int8")
  out["sin_doy"] = np.sin(2 * np.pi * out["day_of_year"] / 365.0).astype(
      "float32"
  )
  out["cos_doy"] = np.cos(2 * np.pi * out["day_of_year"] / 365.0).astype(
      "float32"
  )

  features = ["irradiance_wm2", "temp_c", "hour", "sin_doy", "cos_doy"]
  if len(out) >= 24:
    model = HistGradientBoostingRegressor(
        max_depth=6, max_iter=120, random_state=42
    )
    model.fit(out[features], out["pv_kw"])
    pred_kw = model.predict(out[features])
  else:
    pred_kw = capacity_kwp * (out["irradiance_wm2"].to_numpy() / 1000.0) * 0.85

  out["predicted_kw"] = np.clip(pred_kw, 0.0, capacity_kwp * 1.15).astype(
      "float32"
  )
  out["specific_yield_kw_per_kwp"] = np.where(
      capacity_kwp > 0, out["pv_kw"] / capacity_kwp, 0.0
  ).astype("float32")

  clear_mask = (out["irradiance_wm2"] >= 550.0) & (out["predicted_kw"] >= 0.25)
  out["clear_ratio"] = np.where(
      clear_mask,
      np.clip(out["pv_kw"] / np.maximum(out["predicted_kw"], 0.01), 0.0, 1.5),
      np.nan,
  )
  out["rolling_soiling_ratio"] = (
      out["clear_ratio"].rolling(window=48, min_periods=5).mean().astype("float32")
  )
  return out


def build_ai_summary(df: pd.DataFrame, soiling_threshold: float) -> str:
  latest_ts = df["timestamp"].max()
  today_df = df[df["timestamp"].dt.date == latest_ts.date()]
  today_kwh = float(today_df["energy_kwh"].sum())
  today_pred_kwh = float((today_df["predicted_kw"] * 0.25).sum())

  valid_ratios = df["clear_ratio"].dropna()
  recent_ratio = (
      float(valid_ratios.tail(40).mean()) if not valid_ratios.empty else np.nan
  )
  active_season = str(df["season"].iloc[-1])

  lines = [
      (
          f"**Status ({latest_ts.strftime('%Y-%m-%d %H:%M')}) — Season:"
          f" {active_season}:**"
      ),
      (
          f"- Logged energy on latest day: **{today_kwh:.2f} kWh** vs. model"
          f" baseline **{today_pred_kwh:.2f} kWh**."
      ),
  ]

  if np.isnan(recent_ratio):
    lines.append(
        "- Soiling check: Not enough high-irradiance intervals yet to compute"
        " a reliable clear-sky ratio."
    )
  elif recent_ratio < soiling_threshold:
    drop_pct = (1.0 - recent_ratio) * 100.0
    lines.append(
        f"- **Soiling / Shading Alert:** High-irradiance output is"
        f" **{drop_pct:.1f}% below** expected ({recent_ratio:.2f} ratio)."
        " Consider inspecting panels for dust, bird droppings, or new shading."
    )
  else:
    lines.append(
        f"- **Soiling Check Healthy:** High-irradiance performance ratio is"
        f" **{recent_ratio:.2f}** (above your {soiling_threshold:.2f}"
        " threshold)."
    )

  lines.append(
      "- *Note: Automated ML alerts are diagnostic aids—always verify against"
      " physical panel inspection, inverter fault codes, and a qualified"
      " technician.*"
  )
  return "\n".join(lines)


# --- Sidebar Controls ---
st.sidebar.header("Deye System & AI Settings")
capacity_kwp = st.sidebar.number_input(
    "System Capacity (kWp)",
    min_value=0.5,
    max_value=500.0,
    value=5.0,
    step=0.5,
)
soiling_threshold = st.sidebar.slider(
    "Soiling Alert Ratio Threshold",
    min_value=0.70,
    max_value=0.98,
    value=0.90,
    step=0.01,
)

data_mode = st.sidebar.radio(
    "Data Source",
    ["Demo Deye Data", "Upload Deye/Logger CSV", "Open-Meteo Weather Preview"],
)

if data_mode == "Upload Deye/Logger CSV":
  uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
  if uploaded_file is not None:
    try:
      base_df = normalize_uploaded_csv(uploaded_file)
    except Exception as exc:
      st.error(f"Could not parse CSV: {exc}")
      base_df = generate_synthetic_deye_data(capacity_kwp=capacity_kwp)
  else:
    st.sidebar.info(
        "Upload a CSV with timestamp and kW columns, or view demo data."
    )
    base_df = generate_synthetic_deye_data(capacity_kwp=capacity_kwp)
elif data_mode == "Open-Meteo Weather Preview":
  lat = st.sidebar.number_input("Latitude", value=22.5645, format="%.4f")
  lon = st.sidebar.number_input("Longitude", value=72.9289, format="%.4f")
  w_df = fetch_open_meteo_solar(lat=lat, lon=lon, past_days=14, forecast_days=2)
  if not w_df.empty:
    base_df = pd.DataFrame({
        "timestamp": w_df["timestamp"],
        "pv_kw": np.clip(
            capacity_kwp * (w_df["irradiance_wm2"] / 1000.0) * 0.85,
            0.0,
            capacity_kwp,
        ),
        "irradiance_wm2": w_df["irradiance_wm2"].fillna(0.0),
        "temp_c": w_df["temp_c"].fillna(25.0),
    })
    base_df["energy_kwh"] = base_df["pv_kw"] * 1.0
    base_df["season"] = base_df["timestamp"].dt.month.apply(
        lambda m: classify_season(int(m))
    )
  else:
    base_df = generate_synthetic_deye_data(capacity_kwp=capacity_kwp)
else:
  drift = st.sidebar.slider(
      "Simulated Clear-Day Ratio (Recent)",
      min_value=0.72,
      max_value=1.02,
      value=0.86,
      step=0.01,
  )
  base_df = generate_synthetic_deye_data(
      capacity_kwp=capacity_kwp, days=90, soiling_drift=drift
  )

df = add_features_and_predict(base_df, capacity_kwp=capacity_kwp)

# --- Header & KPIs ---
st.title("☀️ Deye AI Solar Dashboard")
st.caption(
    "Time-wise generation, season-aware baselines, soiling detection, and"
    " forecasting"
)

st.markdown(build_ai_summary(df, soiling_threshold=soiling_threshold))

latest_row = df.iloc[-1]
valid_ratios = df["clear_ratio"].dropna()
latest_ratio = (
    float(valid_ratios.tail(40).mean()) if not valid_ratios.empty else np.nan
)
latest_day_kwh = float(
    df[df["timestamp"].dt.date == latest_row["timestamp"].date()][
        "energy_kwh"
    ].sum()
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest PV Power", f"{latest_row['pv_kw']:.2f} kW")
c2.metric("Predicted Power", f"{latest_row['predicted_kw']:.2f} kW")
c3.metric("Latest Day Yield", f"{latest_day_kwh:.2f} kWh")
c4.metric(
    "Clear-Day Ratio", f"{latest_ratio:.2f}" if not np.isnan(latest_ratio) else "N/A"
)

# --- Time-Wise Filter & Chart ---
st.subheader("Time-Wise Generation: Actual vs. Predicted (kW)")
days_window = st.slider(
    "Show last N days",
    min_value=1,
    max_value=max(1, int((df["timestamp"].max() - df["timestamp"].min()).days) + 1),
    value=min(
        7, max(1, int((df["timestamp"].max() - df["timestamp"].min()).days) + 1)
    ),
)
cutoff = df["timestamp"].max() - pd.Timedelta(days=days_window)
view_df = df[df["timestamp"] >= cutoff]

st.line_chart(
    view_df.set_index("timestamp")[["pv_kw", "predicted_kw"]],
    height=320,
)

# --- Soiling Trend & Seasonal Breakdown ---
col_left, col_right = st.columns(2)

with col_left:
  st.subheader("Soiling & Clear-Sky Ratio Trend")
  soil_df = df.dropna(subset=["clear_ratio"]).set_index("timestamp")[
      ["clear_ratio", "rolling_soiling_ratio"]
  ]
  if not soil_df.empty:
    st.line_chart(soil_df.tail(300), height=260)
  else:
    st.info(
        "High-irradiance intervals (≥ 550 W/m²) will populate the soiling"
        " ratio chart."
    )

with col_right:
  st.subheader("Season-Aware Summary")
  seasonal_tbl = (
      df.groupby("season", observed=False)[
          ["pv_kw", "predicted_kw", "specific_yield_kw_per_kwp", "irradiance_wm2"]
      ]
      .mean()
      .round(3)
  )
  st.dataframe(seasonal_tbl, width="stretch")
