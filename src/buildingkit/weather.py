"""The weather at one site on a UTC time axis, the input of every weather-dependent function (CP14)."""

import functools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from buildingkit.errors import raise_on_problems
from buildingkit.solar import SunPosition, sun_position

IRRADIANCE_COLUMNS = ("ghi_w_per_m2", "dni_w_per_m2", "dhi_w_per_m2")
WEATHER_COLUMNS = (*IRRADIANCE_COLUMNS, "temperature_c", "wind_speed_m_per_s")
MAX_LATITUDE_DEG = 90.0
MAX_LONGITUDE_DEG = 180.0


@dataclass(frozen=True, eq=False)
class Weather:
    """The weather at one site.

    `frame` holds WEATHER_COLUMNS on a tz-aware UTC DatetimeIndex: global horizontal, direct normal and diffuse
    horizontal irradiance (W/m²), air temperature (°C) and wind speed (m/s). The sun is placed at the index stamps,
    so a mean over an interval is stamped at the interval's middle. `latitude_deg` and `longitude_deg` locate the
    site in WGS 84. The frame is copied; the caller's stays untouched.
    """

    frame: pd.DataFrame
    latitude_deg: float
    longitude_deg: float

    def __post_init__(self) -> None:
        raise_on_problems(_problems(self.frame, self.latitude_deg, self.longitude_deg))
        object.__setattr__(self, "frame", self.frame[list(WEATHER_COLUMNS)].astype("float64"))

    @property
    def index(self) -> pd.DatetimeIndex:
        """The UTC time axis."""
        index = self.frame.index
        assert isinstance(index, pd.DatetimeIndex)
        return index

    @property
    def temperature_c(self) -> pd.Series:
        """The air temperature (°C)."""
        return self.frame["temperature_c"]

    @property
    def wind_speed_m_per_s(self) -> pd.Series:
        """The wind speed (m/s)."""
        return self.frame["wind_speed_m_per_s"]

    @property
    def horizontal(self) -> pd.DataFrame:
        """The irradiance columns (W/m²)."""
        return self.frame[list(IRRADIANCE_COLUMNS)]

    @functools.cached_property
    def sun(self) -> SunPosition:
        """The solar position at every step; computed once per weather and kept (a read-only cache)."""
        return sun_position(self.index, self.latitude_deg, self.longitude_deg)


def _problems(frame: pd.DataFrame, latitude_deg: float, longitude_deg: float) -> list[str]:
    missing = [column for column in WEATHER_COLUMNS if column not in frame.columns]
    problems = [f"weather: missing columns {missing}"] if missing else []
    problems += _index_problems(frame.index)
    if not missing:
        values = frame[list(WEATHER_COLUMNS)].to_numpy(dtype=np.float64)
        problems += [
            f"weather: {column} is not finite"
            for column, ok in zip(WEATHER_COLUMNS, np.isfinite(values).all(axis=0), strict=True)
            if not ok
        ]
        negative = [column for column in (*IRRADIANCE_COLUMNS, "wind_speed_m_per_s") if (frame[column] < 0).any()]
        problems += [f"weather: {column} is negative" for column in negative]
    if not abs(latitude_deg) <= MAX_LATITUDE_DEG:
        problems.append(f"weather: latitude {latitude_deg} deg is outside ±{MAX_LATITUDE_DEG:g}")
    if not abs(longitude_deg) <= MAX_LONGITUDE_DEG:
        problems.append(f"weather: longitude {longitude_deg} deg is outside ±{MAX_LONGITUDE_DEG:g}")
    return problems


def _index_problems(index: pd.Index) -> list[str]:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        return ["weather: the index is not a tz-aware UTC DatetimeIndex"]
    if len(index) == 0:
        return ["weather: no steps"]
    if not index.is_monotonic_increasing or not index.is_unique:
        return ["weather: the index is not strictly increasing"]
    return []
