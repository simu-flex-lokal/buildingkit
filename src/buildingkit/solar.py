"""Solar geometry, irradiance on tilted planes and the Sandia PV model: the one module that imports pvlib (CP8).

Every function takes plain arrays and series and returns the project's own types; irradiance in W/m², angles in
degrees, the azimuth clockwise from north (180 = south), the tilt from the horizontal (90 = vertical).
"""

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pandas as pd
import pvlib

FloatArray = npt.NDArray[np.float64]

#: Ground reflectance for the reflected part of the irradiance on tilted planes (tsib's PV value).
ALBEDO_FACTOR = 0.2
#: tsib's module, taken from pvlib's bundled Sandia module library.
SANDIA_MODULE = "Hanwha_HSL60P6_PA_4_250T__2013_"
#: tsib's micro inverter, taken from pvlib's bundled CEC inverter library (tsib carried its 2014 entry).
CEC_INVERTER = "ABB__MICRO_0_25_I_OUTD_US_208__208V_"
#: The Sandia cell temperature model of a rack-mounted glass-glass module (tsib).
SAPM_MOUNTING = "open_rack_glass_glass"


@dataclass(frozen=True, eq=False)
class SunPosition:
    """The sun seen from one site at every step: apparent zenith and azimuth, the relative (not pressure-corrected)
    and absolute airmass, and the extraterrestrial normal irradiance; airmass is NaN while the sun is down."""

    apparent_zenith_deg: pd.Series
    azimuth_deg: pd.Series
    relative_airmass_ratio: pd.Series
    absolute_airmass_ratio: pd.Series
    extraterrestrial_w_per_m2: pd.Series


@dataclass(frozen=True, eq=False)
class PlaneIrradiance:
    """Irradiance on a set of planes, one column per plane: global, beam and diffuse (W/m²), angle of incidence."""

    global_w_per_m2: FloatArray
    direct_w_per_m2: FloatArray
    diffuse_w_per_m2: FloatArray
    incidence_deg: FloatArray


def sun_position(index: pd.DatetimeIndex, latitude_deg: float, longitude_deg: float) -> SunPosition:
    """The solar position (NREL SPA) at the stamps of `index` for a site in WGS 84."""
    position = pvlib.solarposition.get_solarposition(index, latitude_deg, longitude_deg)
    relative = pvlib.atmosphere.get_relative_airmass(position["apparent_zenith"])
    # Day of year as numbers: pvlib's DatetimeIndex path uses an attribute pandas 3.1 deprecates.
    extraterrestrial = pvlib.irradiance.get_extra_radiation(index.day_of_year.to_numpy())
    return SunPosition(
        apparent_zenith_deg=position["apparent_zenith"],
        azimuth_deg=position["azimuth"],
        relative_airmass_ratio=relative,
        absolute_airmass_ratio=pvlib.atmosphere.get_absolute_airmass(relative),
        extraterrestrial_w_per_m2=pd.Series(extraterrestrial, index=index),
    )


def plane_irradiance(
    sun: SunPosition, horizontal: pd.DataFrame, tilt_deg: FloatArray, azimuth_deg: FloatArray
) -> PlaneIrradiance:
    """Irradiance on planes of the given tilts and azimuths (one column each), with Perez's sky diffuse model.

    `horizontal` holds `ghi_w_per_m2`, `dni_w_per_m2` and `dhi_w_per_m2`. Steps without sun give no irradiance.
    """
    column = functools.partial(np.asarray, dtype=np.float64)
    total = pvlib.irradiance.get_total_irradiance(
        tilt_deg[None, :],
        azimuth_deg[None, :],
        column(sun.apparent_zenith_deg)[:, None],
        column(sun.azimuth_deg)[:, None],
        dni=column(horizontal["dni_w_per_m2"])[:, None],
        ghi=column(horizontal["ghi_w_per_m2"])[:, None],
        dhi=column(horizontal["dhi_w_per_m2"])[:, None],
        dni_extra=column(sun.extraterrestrial_w_per_m2)[:, None],
        airmass=column(sun.relative_airmass_ratio)[:, None],
        albedo=ALBEDO_FACTOR,
        model="perez",
    )
    incidence = pvlib.irradiance.aoi(
        tilt_deg[None, :],
        azimuth_deg[None, :],
        column(sun.apparent_zenith_deg)[:, None],
        column(sun.azimuth_deg)[:, None],
    )
    shape = (len(sun.azimuth_deg), len(tilt_deg))
    return PlaneIrradiance(
        global_w_per_m2=_filled(total["poa_global"], shape),
        direct_w_per_m2=_filled(total["poa_direct"], shape),
        diffuse_w_per_m2=_filled(total["poa_diffuse"], shape),
        incidence_deg=np.broadcast_to(np.asarray(incidence, dtype=np.float64), shape).copy(),
    )


def sandia_power_kw_per_kwp(
    plane: PlaneIrradiance, sun: SunPosition, temperature_c: pd.Series, wind_speed_m_per_s: pd.Series
) -> FloatArray:
    """AC power per kWp of the Sandia module behind its micro inverter on each plane (kW/kWp), never negative."""
    temperature = np.asarray(temperature_c, dtype=np.float64)[:, None]
    wind = np.asarray(wind_speed_m_per_s, dtype=np.float64)[:, None]
    cell_c = pvlib.temperature.sapm_cell(
        plane.global_w_per_m2,
        temperature,
        wind,
        **pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"][SAPM_MOUNTING],
    )
    module = _module()
    effective = pvlib.pvsystem.sapm_effective_irradiance(
        plane.direct_w_per_m2,
        plane.diffuse_w_per_m2,
        np.asarray(sun.absolute_airmass_ratio, dtype=np.float64)[:, None],
        plane.incidence_deg,
        module,
    )
    # Without effective irradiance the Sandia voltage equations take log(0) and give NaN; the power is 0 there.
    with np.errstate(invalid="ignore", divide="ignore"):
        direct_current = pvlib.pvsystem.sapm(effective, cell_c, module)
        alternating_w = pvlib.inverter.sandia(direct_current["v_mp"], direct_current["p_mp"], _inverter())
    peak_w = module["Impo"] * module["Vmpo"]
    power = np.nan_to_num(np.asarray(alternating_w, dtype=np.float64) / peak_w, nan=0.0)
    return np.clip(power, 0.0, None)


def _filled(values: object, shape: tuple[int, int]) -> FloatArray:
    """`values` broadcast to `shape` as floats, NaN (sun down) as 0."""
    return np.nan_to_num(np.broadcast_to(np.asarray(values, dtype=np.float64), shape), nan=0.0)


@functools.cache
def _module() -> Mapping[str, float]:
    """The Sandia parameters of SANDIA_MODULE; a read-only cache of pvlib's static library."""
    return MappingProxyType(pvlib.pvsystem.retrieve_sam("SandiaMod")[SANDIA_MODULE].to_dict())


@functools.cache
def _inverter() -> Mapping[str, float]:
    """The CEC parameters of CEC_INVERTER; a read-only cache of pvlib's static library."""
    return MappingProxyType(pvlib.pvsystem.retrieve_sam("cecinverter")[CEC_INVERTER].to_dict())
