"""The AC power of a building's rooftop PV, from the PV capacity the generator placed on each roof surface."""

import numpy as np
import pandas as pd

from buildingkit.description import BuildingDescription
from buildingkit.solar import plane_irradiance, sandia_power_kw_per_kwp
from buildingkit.weather import Weather

#: Roofs up to this tilt are flat (the generator's rule; tsib: `roofTilt > 10` is pitched).
FLAT_ROOF_TILT_DEG = 10.0
#: On a flat roof the modules stand on racks at this tilt, facing south (tsib).
RACK_TILT_DEG = 30.0
RACK_AZIMUTH_DEG = 180.0
#: Losses for soiling, mismatch, diodes and DC wiring on a pitched roof, and on a flat roof with the shading
#: between the rows on top (tsib).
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
