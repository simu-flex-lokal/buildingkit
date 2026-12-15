"""The collector yield against its efficiency curve by hand, on irradiance from pvlib called directly."""

import numpy as np
import pvlib
import pytest

from buildingkit import solar_thermal_yield_kw_per_m2
from buildingkit.solar_thermal import collector_heat_w_per_m2


def test_the_collector_follows_its_efficiency_curve():
    heat = collector_heat_w_per_m2(np.array([800.0, 100.0, 0.0, 800.0]), np.array([35.0, 35.0, 35.0, -5.0]))

    # 0.791 · 800 − 4.47 · 35 − 0.0069 · 35² = 467.8975; at 100 W/m² the losses win; a colder collector gains
    assert heat == pytest.approx([467.8975, 0.0, 0.0, 0.791 * 800 + 4.47 * 5 - 0.0069 * 25])


def test_the_yield_takes_the_irradiance_on_the_collector_plane(week_weather):
    yield_kw_per_m2 = solar_thermal_yield_kw_per_m2(week_weather, 45.0, 180.0)

    frame, sun = week_weather.frame, week_weather.sun
    plane = pvlib.irradiance.get_total_irradiance(
        45.0,
        180.0,
        sun.apparent_zenith_deg,
        sun.azimuth_deg,
        frame["dni_w_per_m2"],
        frame["ghi_w_per_m2"],
        frame["dhi_w_per_m2"],
        dni_extra=sun.extraterrestrial_w_per_m2,
        airmass=sun.relative_airmass_ratio,
        albedo=0.2,
        model="perez",
    )["poa_global"].fillna(0.0)
    expected = collector_heat_w_per_m2(plane.to_numpy(), 45.0 - frame["temperature_c"].to_numpy()) / 1000
    np.testing.assert_allclose(yield_kw_per_m2.to_numpy(), expected, rtol=1e-12, atol=1e-12)
    assert 0.3 < yield_kw_per_m2.max() < 0.8
