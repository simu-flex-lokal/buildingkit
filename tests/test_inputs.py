"""The building description and the weather are checked at the boundary, every problem at once (CP7)."""

import numpy as np
import pandas as pd
import pytest
from conftest import LATITUDE_DEG, LONGITUDE_DEG, box, box_surfaces, reichshof_frame

from buildingkit import BuildingDescription, InputError, Weather, thermal_scalars


def physics_row() -> dict[str, object]:
    return {
        "objectid": "DENW1",
        "tabula_archetype": "DE.N.SFH.05.Gen",
        "heated_area_m2": 100.0,
        "g_value_factor": 0.6,
        "thermal_mass_class": "medium",
        "transmission_w_per_k": 160.0,
        "ventilation_w_per_k": 50.0,
        "design_heat_load_kw": 7.0,
        "supply_temperature_c": 55.0,
    }


def surface_rows() -> pd.DataFrame:
    surfaces = box_surfaces()
    return pd.DataFrame(
        {
            "objectid": "DENW1",
            "element": surfaces.element,
            "azimuth_deg": surfaces.azimuth_deg,
            "tilt_deg": surfaces.tilt_deg,
            "area_m2": surfaces.area_m2,
            "u_value_w_per_m2k": surfaces.u_value_w_per_m2k,
            "tabula_variant": 1,
            "pv_kwp": surfaces.pv_kwp,
        }
    )


def test_a_building_is_read_from_the_rows_of_the_generator_tables():
    building = BuildingDescription.from_tables(physics_row(), surface_rows())

    assert thermal_scalars(building) == thermal_scalars(box())


def test_reading_leaves_the_rows_untouched_and_the_arrays_read_only():
    rows = surface_rows()
    before = rows.copy()

    building = BuildingDescription.from_tables(pd.Series(physics_row()), rows)

    pd.testing.assert_frame_equal(rows, before)
    with pytest.raises(ValueError, match="read-only"):
        building.surfaces.area_m2[0] = 1.0


def test_missing_fields_and_columns_are_reported_at_once():
    physics = {key: value for key, value in physics_row().items() if key != "heated_area_m2"}

    with pytest.raises(InputError) as raised:
        BuildingDescription.from_tables(physics, surface_rows().drop(columns=["tilt_deg", "pv_kwp"]))
    assert raised.value.problems == (
        "physics: missing heated_area_m2",
        "surfaces: missing column tilt_deg",
        "surfaces: missing column pv_kwp",
    )


def test_every_problem_of_a_building_is_reported_at_once():
    with pytest.raises(InputError) as raised:
        box(heated_area_m2=0.0, g_value_factor=1.2, thermal_mass_class="solid", transmission_w_per_k=float("nan"))
    assert [problem.split(" is")[0] for problem in raised.value.problems] == [
        "building: heated_area_m2",
        "building: g_value_factor",
        "building: thermal_mass_class 'solid'",
        "building: transmission_w_per_k",
    ]


def test_every_problem_of_the_surfaces_is_reported_at_once():
    with pytest.raises(InputError) as raised:
        box_surfaces(
            element=np.array(["wall", "door", "window", "window", "roof", "floor"]),
            area_m2=np.array([50.0, 50.0, 0.0, 10.0, 100.0, 100.0]),
            azimuth_deg=np.array([180.0, 270.0, np.nan, 360.0, np.nan, np.nan]),
            pv_kwp=np.array([1.0, 0, 0, 0, 2.0, -1.0]),
        )
    assert [problem.split(": ")[1] for problem in raised.value.problems] == [
        "element none of ['wall', 'roof', 'floor', 'window']",
        "area not positive",
        "azimuth outside [0, 360) deg",
        "wall or window without azimuth",
        "pv_kwp negative or not finite",
        "PV on a surface that is no roof",
    ]


def test_a_building_without_transmission_surfaces_is_refused():
    with pytest.raises(InputError, match="no transmission"):
        box(surfaces=box_surfaces(u_value_w_per_m2k=np.zeros(6)))


def test_the_weather_needs_its_columns_on_a_utc_axis():
    frame = reichshof_frame().iloc[:48]
    local = frame.tz_convert("Europe/Berlin")
    broken = frame.drop(columns="wind_speed_m_per_s").assign(ghi_w_per_m2=-1.0, dni_w_per_m2=np.nan)

    with pytest.raises(InputError, match="UTC"):
        Weather(local, LATITUDE_DEG, LONGITUDE_DEG)
    with pytest.raises(InputError) as raised:
        Weather(broken, 95.0, LONGITUDE_DEG)
    assert raised.value.problems == (
        "weather: missing columns ['wind_speed_m_per_s']",
        "weather: latitude 95.0 deg is outside ±90",
    )
    with pytest.raises(InputError) as raised:
        Weather(frame.assign(ghi_w_per_m2=-1.0, dni_w_per_m2=np.nan), LATITUDE_DEG, LONGITUDE_DEG)
    assert raised.value.problems == ("weather: dni_w_per_m2 is not finite", "weather: ghi_w_per_m2 is negative")


def test_the_weather_copies_its_frame():
    frame = reichshof_frame().iloc[:48]
    weather = Weather(frame.assign(extra=1.0), LATITUDE_DEG, LONGITUDE_DEG)

    frame.iloc[0, 0] = 999.0
    assert weather.frame.iloc[0, 0] != 999.0
    assert "extra" not in weather.frame.columns
