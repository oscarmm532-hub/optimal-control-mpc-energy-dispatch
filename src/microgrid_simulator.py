import numpy as np
import pandas as pd


def generate_microgrid_profile(
    n_days: int = 3,
    peak_tariff_usd: float = 0.38,
    base_tariff_usd: float = 0.11,
    solar_capacity_kw: float = 18.0,
    seed: int = 42,
) -> pd.DataFrame:
  """Genera perfiles horarios realistas de demanda, solar y tarifas Time-of-Use."""
  rng = np.random.default_rng(seed)
  hours = np.arange(n_days * 24)
  hour_of_day = hours % 24

  # Perfil de demanda industrial/comercial (doble pico: mañana y tarde-noche)
  base_load = (
      10.0
      + 7.5 * np.exp(-0.5 * ((hour_of_day - 10.5) / 2.6) ** 2)
      + 11.0 * np.exp(-0.5 * ((hour_of_day - 19.0) / 2.4) ** 2)
  )
  load_kw = np.clip(base_load + rng.normal(0.0, 0.9, size=len(hours)), 5.0, None)

  # Perfil solar fotovoltaico con nubosidad aleatoria por día
  cloud_factor = np.repeat(rng.uniform(0.72, 1.0, size=n_days), 24)
  solar_curve = np.maximum(0.0, np.sin((hour_of_day - 6.0) * np.pi / 12.0)) ** 1.35
  solar_kw = solar_capacity_kw * solar_curve * cloud_factor
  solar_kw[(hour_of_day < 6) | (hour_of_day > 18)] = 0.0

  # Tarifas horarias dinámicas Time-of-Use (valle, llano, punta)
  tariff = np.full(len(hours), base_tariff_usd, dtype=float)
  mid_mask = ((hour_of_day >= 7) & (hour_of_day < 17)) | ((hour_of_day >= 22) & (hour_of_day < 24))
  peak_mask = (hour_of_day >= 17) & (hour_of_day < 22)
  mid_price = base_tariff_usd + 0.42 * (peak_tariff_usd - base_tariff_usd)
  tariff[mid_mask] = mid_price
  tariff[peak_mask] = peak_tariff_usd
  tariff = np.clip(tariff + rng.normal(0.0, 0.008, size=len(hours)), 0.05, None)

  # Demanda neta antes de usar la batería
  net_load_kw = load_kw - solar_kw

  return pd.DataFrame({
      "hour": hours,
      "hour_of_day": hour_of_day,
      "load_kw": np.round(load_kw, 3),
      "solar_kw": np.round(solar_kw, 3),
      "net_load_kw": np.round(net_load_kw, 3),
      "tariff_usd_kwh": np.round(tariff, 4),
  })
