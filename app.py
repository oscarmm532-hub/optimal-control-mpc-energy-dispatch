import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from microgrid_simulator import generate_microgrid_profile
from mpc_controller import run_mpc_dispatch

st.set_page_config(
    page_title="MPC Optimal Microgrid Energy Dispatch",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Model Predictive Control (MPC) Microgrid Energy Dispatch")
st.markdown(
    "Receding-horizon optimal control console built with **Python**, **NumPy**, **SciPy**,"
    " **Pandas**, **Matplotlib**, and **Streamlit** optimizing battery charge/discharge schedules"
    " under **Time-of-Use tariffs**, **solar uncertainty**, and **peak-shaving penalties**."
)

with st.sidebar:
  st.header("Microgrid & MPC Parameters")
  battery_kwh = st.slider("Battery Capacity (kWh)", 20, 80, 40, 5)
  max_power_kw = st.slider("Max Inverter Power (kW)", 5, 20, 10, 1)
  horizon_h = st.slider("MPC Prediction Horizon (hours)", 4, 20, 12, 2)
  efficiency = st.slider("Charge/Discharge Efficiency", 0.80, 0.98, 0.92, 0.02)
  peak_tariff = st.slider("Peak Tariff ($/kWh)", 0.22, 0.60, 0.38, 0.02)
  n_days = st.slider("Simulation Days", 2, 5, 3, 1)

df_prof = generate_microgrid_profile(
    n_days=n_days,
    peak_tariff_usd=peak_tariff,
    base_tariff_usd=0.11,
    solar_capacity_kw=18.0,
    seed=42,
)
res = run_mpc_dispatch(
    df_prof,
    horizon_h=horizon_h,
    battery_kwh=float(battery_kwh),
    max_power_kw=float(max_power_kw),
    efficiency=float(efficiency),
    seed=42,
)
df_d = res["dispatch_df"]

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "MPC Total Electricity Cost",
    f"${res['mpc_cost_usd']:.2f}",
    delta=f"-{res['savings_vs_greedy_pct']:.1f}% vs Greedy",
)
m2.metric("Greedy Baseline Cost", f"${res['greedy_cost_usd']:.2f}")
m3.metric(
    "Peak Grid Import (MPC)",
    f"{res['peak_grid_mpc_kw']:.1f} kW",
    delta=f"{res['peak_grid_mpc_kw'] - res['peak_grid_greedy_kw']:+.1f} kW vs Greedy",
)
m4.metric("Savings vs. No Battery", f"{res['savings_vs_nobat_pct']:.1f}%")

col_grid, col_soc = st.columns([1.15, 0.95])

with col_grid:
  st.subheader("1. Grid Import Power & Time-of-Use Tariffs")
  fig1, ax1 = plt.subplots(figsize=(7.0, 4.1), dpi=150)
  ax1.plot(df_d["hour"], df_d["grid_kw_greedy"], color="#dc2626", linestyle="--", linewidth=1.8, alpha=0.85, label="Grid Import (Greedy)")
  ax1.plot(df_d["hour"], df_d["grid_kw_mpc"], color="#2563eb", linewidth=2.2, label="Grid Import (MPC)")
  ax1.fill_between(df_d["hour"], df_d["grid_kw_mpc"], color="#2563eb", alpha=0.10)
  ax1.set_xlabel("Simulation Hour")
  ax1.set_ylabel("Grid Import Power (kW)")
  ax1.grid(True, linestyle="--", alpha=0.35)

  ax1_r = ax1.twinx()
  ax1_r.step(df_d["hour"], df_d["tariff_usd_kwh"], where="post", color="#f59e0b", linewidth=1.6, alpha=0.8, label="Tariff ($/kWh)")
  ax1_r.set_ylabel("Tariff ($/kWh)", color="#b45309")

  lines_l, labels_l = ax1.get_legend_handles_labels()
  lines_r, labels_r = ax1_r.get_legend_handles_labels()
  ax1.legend(lines_l + lines_r, labels_l + labels_r, fontsize=8.0, loc="upper left")
  plt.tight_layout()
  st.pyplot(fig1)

with col_soc:
  st.subheader("2. Battery State of Charge (SoC) Trajectory")
  fig2, ax2 = plt.subplots(figsize=(6.2, 4.1), dpi=150)
  ax2.plot(df_d["hour"], df_d["soc_kwh_greedy"], color="#dc2626", linestyle="--", linewidth=1.9, label="Greedy SoC (kWh)")
  ax2.plot(df_d["hour"], df_d["soc_kwh_mpc"], color="#10b981", linewidth=2.3, label="MPC SoC (kWh)")
  ax2.axhline(battery_kwh * 0.95, color="#111827", linestyle=":", linewidth=1.1, label="SoC Max / Min Bounds")
  ax2.axhline(battery_kwh * 0.10, color="#111827", linestyle=":", linewidth=1.1)
  ax2.set_xlabel("Simulation Hour")
  ax2.set_ylabel("Stored Energy (kWh)")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.2, loc="lower left")
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

col_cost, col_tbl = st.columns([1.0, 1.1])

with col_cost:
  st.subheader("3. Cumulative Electricity Cost Comparison")
  fig3, ax3 = plt.subplots(figsize=(6.2, 3.6), dpi=150)
  ax3.plot(df_d["hour"], df_d["cost_usd_greedy"].cumsum(), color="#dc2626", linestyle="--", linewidth=2.1, label="Greedy Baseline")
  ax3.plot(df_d["hour"], df_d["cost_usd_mpc"].cumsum(), color="#2563eb", linewidth=2.4, label="Receding-Horizon MPC")
  ax3.set_xlabel("Simulation Hour")
  ax3.set_ylabel("Cumulative Cost (USD)")
  ax3.grid(True, linestyle="--", alpha=0.35)
  ax3.legend(fontsize=8.5, loc="upper left")
  plt.tight_layout()
  st.pyplot(fig3)

with col_tbl:
  st.subheader("4. Hourly Dispatch Schedule (Sample)")
  show_cols = [
      "hour",
      "load_kw",
      "solar_kw",
      "tariff_usd_kwh",
      "battery_kw_mpc",
      "soc_kwh_mpc",
      "grid_kw_mpc",
  ]
  st.dataframe(df_d[show_cols].head(12), use_container_width=True, hide_index=True)
