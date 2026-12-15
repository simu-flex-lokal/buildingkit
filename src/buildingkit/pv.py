"""The AC power of PV modules: a building's rooftop PV from the PV capacity the generator placed on each roof surface,
and the power per kWp of modules in any one plane."""

import numpy as np
import pandas as pd

from buildingkit.description import BuildingDescription
from buildingkit.errors import raise_on_problems
from buildingkit.solar import plane_irradiance, sandia_power_kw_per_kwp
from buildingkit.weather import Weather

#: Roofs up to this tilt are flat (the generator's rule; tsib: `roofTilt > 10` is pitched).
FLAT_ROOF_TILT_DEG = 10.0
#: On a flat roof the modules stand on racks at this tilt, facing south (tsib).
RACK_TILT_DEG = 30.0
RACK_AZIMUTH_DEG = 180.0
#: Losses for soiling, mismatch, diodes and DC wiring of modules in their own plane (a pitched roof), and on a flat
#: roof with the shading between the rows on top (tsib).
PITCHED_ROOF_LOSS_SHARE = 0.1
FLAT_ROOF_LOSS_SHARE = 0.2


def pv_yield_kw(building: BuildingDescription, weather: Weather) -> pd.Series:
    """The AC power of the PV on the roofs of `building` (kW), summed over the roof surfaces with `pv_kwp` > 0.

    A pitched roof carries its modules in its own plane; a flat one on racks at RACK_TILT_DEG towards south.
    """
    surfaces = building.surfaces
    has_pv = surfaces.pv_kwp > 0
    is_flat = surfaces.tilt_deg[has_pv] <= FLAT_ROOF_TILT_DEG
    tilt_deg = np.where(is_flat, RACK_TILT_DEG, surfaces.tilt_deg[has_pv])
    azimuth_deg = np.where(is_flat, RACK_AZIMUTH_DEG, surfaces.azimuth_deg[has_pv])
    kept_share = 1 - np.where(is_flat, FLAT_ROOF_LOSS_SHARE, PITCHED_ROOF_LOSS_SHARE)
    plane = plane_irradiance(weather.sun, weather.horizontal, tilt_deg, azimuth_deg)
    power = sandia_power_kw_per_kwp(plane, weather.sun, weather.temperature_c, weather.wind_speed_m_per_s)
    return pd.Series(power @ (surfaces.pv_kwp[has_pv] * kept_share), index=weather.index)


def pv_yield_kw_per_kwp(weather: Weather, tilt_deg: float, azimuth_deg: float) -> pd.Series:
    """The AC power per kWp of modules in the plane of `tilt_deg` and `azimuth_deg` (kW/kWp), less the losses of modules
    in their own plane (PITCHED_ROOF_LOSS_SHARE); for modules the building description does not hold, such as balcony
    PV."""
    raise_on_problems(_plane_problems(tilt_deg, azimuth_deg))
    plane = plane_irradiance(weather.sun, weather.horizontal, np.array([tilt_deg]), np.array([azimuth_deg]))
    power = sandia_power_kw_per_kwp(plane, weather.sun, weather.temperature_c, weather.wind_speed_m_per_s)
    return pd.Series(power[:, 0] * (1 - PITCHED_ROOF_LOSS_SHARE), index=weather.index)


def _plane_problems(tilt_deg: float, azimuth_deg: float) -> list[str]:
    problems = []
    if not 0.0 <= tilt_deg <= 180.0:
        problems.append(f"tilt_deg {tilt_deg} is not in [0, 180]")
    if not 0.0 <= azimuth_deg <= 360.0:
        problems.append(f"azimuth_deg {azimuth_deg} is not in [0, 360]")
    return problems
