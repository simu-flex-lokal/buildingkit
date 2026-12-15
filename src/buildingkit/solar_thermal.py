"""The heat yield of a flat-plate solar thermal collector per m² of collector area, with the efficiency curve
η = c0 − c1·Δθ/G − c2·Δθ²/G of a tested collector (SPF test C1734, as in tsib)."""

import numpy as np
import pandas as pd

from buildingkit.solar import plane_irradiance
from buildingkit.weather import Weather

#: c0, conversion factor of the collector (SPF C1734).
CONVERSION_FACTOR = 0.791
#: c1, linear heat loss coefficient, W/m²K (SPF C1734).
LINEAR_LOSS_W_PER_M2K = 4.47
#: c2, quadratic heat loss coefficient, W/m²K² (SPF C1734).
QUADRATIC_LOSS_W_PER_M2K2 = 0.0069
#: Mean collector temperature (tsib).
COLLECTOR_TEMPERATURE_C = 45.0
W_PER_KW = 1000.0


def solar_thermal_yield_kw_per_m2(weather: Weather, tilt_deg: float, azimuth_deg: float) -> pd.Series:
    """The heat a collector of the given tilt and azimuth delivers per m² of its area (kW/m²)."""
    plane = plane_irradiance(weather.sun, weather.horizontal, np.array([tilt_deg]), np.array([azimuth_deg]))
    irradiance = plane.global_w_per_m2[:, 0]
    difference_k = COLLECTOR_TEMPERATURE_C - weather.temperature_c.to_numpy(dtype=np.float64)
    return pd.Series(collector_heat_w_per_m2(irradiance, difference_k) / W_PER_KW, index=weather.index)


def collector_heat_w_per_m2(
    irradiance_w_per_m2: np.typing.NDArray[np.float64], temperature_difference_k: np.typing.NDArray[np.float64]
) -> np.typing.NDArray[np.float64]:
    """η·G (W/m²) for the irradiance G on the collector and the difference between collector and air; 0 where the
    losses exceed the gain or there is no irradiance."""
    heat = (
        CONVERSION_FACTOR * irradiance_w_per_m2
        - LINEAR_LOSS_W_PER_M2K * temperature_difference_k
        - QUADRATIC_LOSS_W_PER_M2K2 * temperature_difference_k**2
    )
    return np.where(irradiance_w_per_m2 > 0, np.clip(heat, 0.0, None), 0.0)
