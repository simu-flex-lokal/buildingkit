"""The heat gains on the nodes of a building's 5R1C thermal model: solar gains per DIN EN ISO 13790:2008, 11.3
(eqs. 43-46), distributed with the internal gains per annex C (eqs. C.1-C.3), as Schuetz et al. 2017 (eqs. 13-16) use
them.

Per surface k: φ_sol,k = F_sh,k·A_sol,k·I_k − F_r,k·R_se·U_k·A_k·h_r·Δθ_er, with A_sol = (1 − F_F)·F_w·g_gl,n·A for
a window and A_sol = α·R_se·U·A for a wall or roof. Floors face the ground and gain nothing. Then φ_ia = 0.5·φ_int,
φ_m = A_m/A_t·(0.5·φ_int + φ_sol) and φ_st = (1 − A_m/A_t − H_tr,w/(h_ms·A_t))·(0.5·φ_int + φ_sol).
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from buildingkit.description import BuildingDescription, Surfaces
from buildingkit.errors import raise_on_problems
from buildingkit.solar import plane_irradiance
from buildingkit.thermal import MASS_SURFACE_W_PER_M2K, W_PER_KW, ThermalScalars, thermal_scalars
from buildingkit.weather import Weather

FloatArray = npt.NDArray[np.float64]

#: α_S,c, solar absorptance of opaque surfaces (ASHRAE 140:2011, table 5.3; tsib).
SOLAR_ABSORPTANCE_FACTOR = 0.6
#: R_se, external surface resistance, m²K/W (DIN EN ISO 6946, table 1).
EXTERNAL_RESISTANCE_M2K_PER_W = 0.04
#: h_r = 5·ε with ε = 0.9, external radiative heat transfer, W/m²K (DIN EN ISO 13790, 11.4.6).
RADIATIVE_W_PER_M2K = 4.5
#: Δθ_er, mean difference between outdoor air and sky temperature, K (DIN EN ISO 13790, 11.4.6).
SKY_TEMPERATURE_DIFFERENCE_K = 11.0
#: F_F, frame share of a window (TABULA).
FRAME_SHARE = 0.3
#: F_w, correction of g_gl,n for non-perpendicular incidence (TABULA; DIN EN ISO 13790, 11.4.2).
OBLIQUE_INCIDENCE_FACTOR = 0.9
#: F_sh, shading reduction of walls and windows (TABULA F_sh,vert) and of roofs (TABULA F_sh,hor).
VERTICAL_SHADING_FACTOR = 0.6
HORIZONTAL_SHADING_FACTOR = 0.8
#: The share of the internal gains on the air node (DIN EN ISO 13790, eq. C.1).
CONVECTIVE_SHARE = 0.5
SOLAR_ELEMENTS = ("wall", "roof", "window")
SOUTH_DEG = 180.0


@dataclass(frozen=True, eq=False)
class NodeGains:
    """The gains on the air (φ_ia), mass (φ_m) and surface node (φ_st) of the thermal model, kW on the weather's time
    axis."""

    air_kw: pd.Series
    mass_kw: pd.Series
    surface_kw: pd.Series


def node_gains(building: BuildingDescription, weather: Weather, internal_heat_gain_kw: pd.Series) -> NodeGains:
    """The node gains of `building` from the weather and its internal heat gain (kW, on the weather's time axis)."""
    problems = (
        []
        if internal_heat_gain_kw.index.equals(weather.index)
        else ["internal heat gain: not on the weather's time axis"]
    )
    if not np.isfinite(internal_heat_gain_kw.to_numpy(dtype=np.float64)).all():
        problems.append("internal heat gain: not finite")
    raise_on_problems(problems)
    surfaces = building.surfaces
    irradiance = plane_irradiance(weather.sun, weather.horizontal, surfaces.tilt_deg, _azimuth_deg(surfaces))
    solar_kw = solar_gains_kw(surfaces, building.g_value_factor, irradiance.global_w_per_m2)
    gains = distribute(
        internal_heat_gain_kw.to_numpy(dtype=np.float64),
        solar_kw,
        thermal_scalars(building),
        window_w_per_k=surfaces.conductance_w_per_k("window"),
    )
    return NodeGains(*(pd.Series(values, index=weather.index) for values in gains))


def solar_gains_kw(surfaces: Surfaces, g_value_factor: float, irradiance_w_per_m2: FloatArray) -> FloatArray:
    """φ_sol, the solar gains through the envelope per step (kW), from the global irradiance on each surface
    (W/m², one column per surface)."""
    u_area_w_per_k = surfaces.u_value_w_per_m2k * surfaces.area_m2
    is_window, is_wall, is_roof = (surfaces.element == element for element in ("window", "wall", "roof"))
    opaque_aperture_m2 = SOLAR_ABSORPTANCE_FACTOR * EXTERNAL_RESISTANCE_M2K_PER_W * u_area_w_per_k
    window_aperture_m2 = (1 - FRAME_SHARE) * OBLIQUE_INCIDENCE_FACTOR * g_value_factor * surfaces.area_m2
    aperture_m2 = np.select([is_window, is_wall, is_roof], [window_aperture_m2, opaque_aperture_m2, opaque_aperture_m2])
    shading = np.where(is_roof, HORIZONTAL_SHADING_FACTOR, VERTICAL_SHADING_FACTOR)
    # F_r, the view factor to the sky: 1 for a horizontal roof, 0.5 for a wall (DIN EN ISO 13790, 11.4.6)
    sky_view_factor = (1 + np.cos(np.radians(surfaces.tilt_deg))) / 2
    is_solar = np.isin(surfaces.element, SOLAR_ELEMENTS)
    radiation_w = np.sum(
        np.where(is_solar, sky_view_factor * EXTERNAL_RESISTANCE_M2K_PER_W * u_area_w_per_k, 0.0)
        * RADIATIVE_W_PER_M2K
        * SKY_TEMPERATURE_DIFFERENCE_K
    )
    solar_w = irradiance_w_per_m2 @ (shading * aperture_m2) - radiation_w
    return np.asarray(solar_w / W_PER_KW, dtype=np.float64)


def distribute(
    internal_kw: FloatArray, solar_kw: FloatArray, scalars: ThermalScalars, *, window_w_per_k: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """φ_ia, φ_m and φ_st (kW) from the internal and solar gains (kW), per DIN EN ISO 13790, eqs. C.1-C.3.

    `window_w_per_k` is H_tr,w, the windows' U·A as built.
    """
    radiant_kw = (1 - CONVECTIVE_SHARE) * internal_kw + solar_kw
    mass_share = scalars.mass_area_m2 / scalars.surface_area_m2
    window_share = window_w_per_k / (MASS_SURFACE_W_PER_M2K * scalars.surface_area_m2)
    return CONVECTIVE_SHARE * internal_kw, mass_share * radiant_kw, (1 - mass_share - window_share) * radiant_kw


def _azimuth_deg(surfaces: Surfaces) -> FloatArray:
    """The azimuths, south for horizontal surfaces, whose azimuth does not matter."""
    return np.where(np.isnan(surfaces.azimuth_deg), SOUTH_DEG, surfaces.azimuth_deg)
