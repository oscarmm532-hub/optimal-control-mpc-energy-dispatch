import numpy as np
import pandas as pd
from scipy.optimize import minimize


def simulate_greedy_baseline(
    df_profile: pd.DataFrame,
    battery_kwh: float = 40.0,
    max_power_kw: float = 10.0,
    efficiency: float = 0.92,
    soc_init_frac: float = 0.50,
    soc_min_frac: float = 0.10,
    soc_max_frac: float = 0.95,
) -> pd.DataFrame:
  """Estrategia heurística reactiva: carga solo con exceso solar y descarga cuando hay déficit."""
  n = len(df_profile)
  soc = battery_kwh * soc_init_frac
  soc_min = battery_kwh * soc_min_frac
  soc_max = battery_kwh * soc_max_frac

  p_bat = np.zeros(n)  # >0 descarga (inyecta a red/carga), <0 carga
  soc_hist = np.zeros(n)
  grid_kw = np.zeros(n)
  cost_usd = np.zeros(n)

  for t in range(n):
    net = float(df_profile["net_load_kw"].iloc[t])
    price = float(df_profile["tariff_usd_kwh"].iloc[t])

    if net < 0.0:
      # Exceso solar: intentar almacenar
      charge_need = min(-net, max_power_kw, (soc_max - soc) / efficiency)
      p = -max(0.0, charge_need)
    else:
      # Déficit: descargar batería hasta cubrir demanda
      discharge_avail = min(net, max_power_kw, (soc - soc_min) * efficiency)
      p = max(0.0, discharge_avail)

    if p >= 0.0:
      soc -= p / efficiency
    else:
      soc += (-p) * efficiency

    g_kw = max(0.0, net - p)
    p_bat[t] = p
    soc_hist[t] = soc
    grid_kw[t] = g_kw
    cost_usd[t] = g_kw * price

  return pd.DataFrame({
      "hour": df_profile["hour"].values,
      "battery_kw_greedy": np.round(p_bat, 3),
      "soc_kwh_greedy": np.round(soc_hist, 3),
      "grid_kw_greedy": np.round(grid_kw, 3),
      "cost_usd_greedy": np.round(cost_usd, 4),
  })


def run_mpc_dispatch(
    df_profile: pd.DataFrame,
    horizon_h: int = 12,
    battery_kwh: float = 40.0,
    max_power_kw: float = 10.0,
    efficiency: float = 0.92,
    soc_init_frac: float = 0.50,
    soc_min_frac: float = 0.10,
    soc_max_frac: float = 0.95,
    peak_penalty: float = 0.015,
    forecast_noise_std: float = 0.08,
    seed: int = 42,
) -> dict:
  """Control Predictivo por Modelo (MPC) con horizonte deslizante y optimización SLSQP."""
  rng = np.random.default_rng(seed)
  n = len(df_profile)
  soc_curr = battery_kwh * soc_init_frac
  soc_min = battery_kwh * soc_min_frac
  soc_max = battery_kwh * soc_max_frac

  net_real = df_profile["net_load_kw"].to_numpy(dtype=float)
  prices_real = df_profile["tariff_usd_kwh"].to_numpy(dtype=float)

  p_bat_mpc = np.zeros(n)
  soc_mpc = np.zeros(n)
  grid_mpc = np.zeros(n)
  cost_mpc = np.zeros(n)

  for t in range(n):
    h_end = min(n, t + horizon_h)
    h_len = h_end - t

    # Pronóstico con pequeña incertidumbre creciente hacia el futuro
    steps = np.arange(h_len)
    noise_scale = forecast_noise_std * (1.0 + 0.08 * steps)
    net_fc = net_real[t:h_end] * (1.0 + rng.normal(0.0, noise_scale))
    price_fc = prices_real[t:h_end]

    # Variable de decisión u = [discharge_0..H-1, charge_0..H-1] >= 0
    # Separar carga y descarga mantiene la dinámica del SoC lineal y suave
    u0 = np.zeros(2 * h_len)
    bounds = [(0.0, max_power_kw)] * (2 * h_len)

    def objective(u: np.ndarray) -> float:
      dis = u[:h_len]
      chg = u[h_len:]
      g = np.maximum(0.0, net_fc - dis + chg)
      energy_cost = float(np.sum(g * price_fc))
      # Penalización suave por picos de demanda y micro-ciclado
      peak_term = peak_penalty * float(np.sum(g**2))
      cycle_term = 0.002 * float(np.sum(dis + chg))
      # Valor residual del SoC final para no vaciar la batería al cierre del horizonte
      soc_end = soc_curr + np.sum(efficiency * chg - dis / efficiency)
      terminal_val = -float(np.mean(price_fc)) * 0.65 * soc_end
      return energy_cost + peak_term + cycle_term + terminal_val

    # Restricciones de estado de carga en cada paso del horizonte
    constraints = []
    for k in range(h_len):
      def soc_low_con(u: np.ndarray, k_idx: int = k) -> float:
        dis = u[: k_idx + 1]
        chg = u[h_len : h_len + k_idx + 1]
        return soc_curr + float(np.sum(efficiency * chg - dis / efficiency)) - soc_min

      def soc_high_con(u: np.ndarray, k_idx: int = k) -> float:
        dis = u[: k_idx + 1]
        chg = u[h_len : h_len + k_idx + 1]
        return soc_max - (soc_curr + float(np.sum(efficiency * chg - dis / efficiency)))

      constraints.append({"type": "ineq", "fun": soc_low_con})
      constraints.append({"type": "ineq", "fun": soc_high_con})

    res = minimize(
        objective,
        u0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 60, "ftol": 1e-4},
    )

    u_opt = res.x if res.success else u0
    dis_0 = float(np.clip(u_opt[0], 0.0, max_power_kw))
    chg_0 = float(np.clip(u_opt[h_len], 0.0, max_power_kw))

    # Asegurar factibilidad estricta frente al SoC físico real
    max_dis = max(0.0, (soc_curr - soc_min) * efficiency)
    max_chg = max(0.0, (soc_max - soc_curr) / efficiency)
    net_p = np.clip(dis_0 - chg_0, -max_chg, max_dis)

    if net_p >= 0.0:
      soc_curr -= net_p / efficiency
    else:
      soc_curr += (-net_p) * efficiency

    g_real = max(0.0, net_real[t] - net_p)
    p_bat_mpc[t] = net_p
    soc_mpc[t] = soc_curr
    grid_mpc[t] = g_real
    cost_mpc[t] = g_real * prices_real[t]

  df_greedy = simulate_greedy_baseline(
      df_profile,
      battery_kwh=battery_kwh,
      max_power_kw=max_power_kw,
      efficiency=efficiency,
      soc_init_frac=soc_init_frac,
      soc_min_frac=soc_min_frac,
      soc_max_frac=soc_max_frac,
  )

  df_out = df_profile.copy()
  df_out["battery_kw_mpc"] = np.round(p_bat_mpc, 3)
  df_out["soc_kwh_mpc"] = np.round(soc_mpc, 3)
  df_out["grid_kw_mpc"] = np.round(grid_mpc, 3)
  df_out["cost_usd_mpc"] = np.round(cost_mpc, 4)
  df_out["battery_kw_greedy"] = df_greedy["battery_kw_greedy"]
  df_out["soc_kwh_greedy"] = df_greedy["soc_kwh_greedy"]
  df_out["grid_kw_greedy"] = df_greedy["grid_kw_greedy"]
  df_out["cost_usd_greedy"] = df_greedy["cost_usd_greedy"]

  no_bat_cost = float(np.sum(np.maximum(0.0, net_real) * prices_real))
  greedy_cost = float(df_out["cost_usd_greedy"].sum())
  mpc_cost = float(df_out["cost_usd_mpc"].sum())

  return {
      "dispatch_df": df_out,
      "no_battery_cost_usd": round(no_bat_cost, 2),
      "greedy_cost_usd": round(greedy_cost, 2),
      "mpc_cost_usd": round(mpc_cost, 2),
      "savings_vs_greedy_pct": round(((greedy_cost - mpc_cost) / max(1e-6, greedy_cost)) * 100.0, 2),
      "savings_vs_nobat_pct": round(((no_bat_cost - mpc_cost) / max(1e-6, no_bat_cost)) * 100.0, 2),
      "peak_grid_greedy_kw": round(float(df_out["grid_kw_greedy"].max()), 2),
      "peak_grid_mpc_kw": round(float(df_out["grid_kw_mpc"].max()), 2),
  }
