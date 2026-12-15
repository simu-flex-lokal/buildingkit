from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from buildingkit import BuildingDescription, Surfaces, Weather

DATA = Path(__file__).parent / "data"
LATITUDE_DEG, LONGITUDE_DEG = 50.9315, 7.7143


def reichshof_frame() -> pd.DataFrame:
    frame = pd.read_csv(DATA / "reichshof_weather_2025.csv", index_col="time_utc")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


@pytest.fixture(scope="session")
def year_weather() -> Weather:
    return Weather(reichshof_frame(), LATITUDE_DEG, LONGITUDE_DEG)


@pytest.fixture(scope="session")
def week_weather() -> Weather:
    return Weather(reichshof_frame().loc["2025-06-02":"2025-06-08"], LATITUDE_DEG, LONGITUDE_DEG)


def box_surfaces(**changes: np.ndarray) -> Surfaces:
    """A box of 10 m × 10 m: two walls of 50 m² (U 0.5), two windows of 10 m² (U 2.0) facing south and west,
    a flat roof of 100 m² (U 0.3) and a floor of 100 m² (U 0.4); Σ U·A = 160 W/K."""
    columns = {
        "element": np.array(["wall", "wall", "window", "window", "roof", "floor"]),
        "area_m2": np.array([50.0, 50.0, 10.0, 10.0, 100.0, 100.0]),
        "tilt_deg": np.array([90.0, 90.0, 90.0, 90.0, 0.0, 180.0]),
        "azimuth_deg": np.array([180.0, 270.0, 180.0, 270.0, np.nan, np.nan]),
        "u_value_w_per_m2k": np.array([0.5, 0.5, 2.0, 2.0, 0.3, 0.4]),
        "pv_kwp": np.zeros(6),
    }
    return Surfaces(**(columns | changes))


def box(**changes: object) -> BuildingDescription:
    fields: dict[str, object] = {
        "heated_area_m2": 100.0,
        "g_value_factor": 0.6,
        "thermal_mass_class": "medium",
        "transmission_w_per_k": 160.0,
        "ventilation_w_per_k": 50.0,
        "supply_temperature_c": 55.0,
        "surfaces": box_surfaces(),
    }
    return BuildingDescription(**(fields | changes))  # type: ignore[arg-type]
