"""Solar gains and their distribution against hand-computed values of DIN EN ISO 13790 (11.3, annex C), and the
irradiance against pvlib called directly."""

import numpy as np
import pandas as pd
import pvlib
import pytest
from conftest import box

from buildingkit import InputError, node_gains, thermal_scalars
from buildingkit.gains import distribute, solar_gains_kw


def test_solar_gains_of_window_wall_and_roof_follow_the_norm():
    building = box()
    # per surface of the box: wall S, wall W, window S, window W, roof, floor
    irradiance = np.array([[500.0, 0.0, 500.0, 0.0, 800.0, 300.0]])

    solar_kw = solar_gains_kw(building.surfaces, building.g_value_factor, irradiance)

    # window S: 0.6 · (1 − 0.3) · 0.9 · 0.6 · 10 m² · 500 W/m² = 1134 W
    # wall S:   0.6 · 0.6 · 0.04 · 0.5 · 50 m² · 500 W/m²     =  180 W
    # roof:     0.8 · 0.6 · 0.04 · 0.3 · 100 m² · 800 W/m²    =  460.8 W
    # sky radiation, F_r · 0.04 · U·A · 4.5 · 11: walls 2 · 0.5 · 0.04 · 25 · 49.5 = 49.5 W,
    #   windows 2 · 0.5 · 0.04 · 20 · 49.5 = 39.6 W, roof 1 · 0.04 · 30 · 49.5 = 59.4 W; the floor gains nothing
    assert solar_kw == pytest.approx([(1134 + 180 + 460.8 - 49.5 - 39.6 - 59.4) / 1000])


def test_without_sun_only_the_sky_radiation_remains():
    building = box()

    assert solar_gains_kw(building.surfaces, 0.6, np.zeros((1, 6))) == pytest.approx([-0.1485])


def test_internal_and_solar_gains_are_distributed_over_the_nodes_by_annex_c():
    scalars = thermal_scalars(box())

    air, mass, surface = distribute(np.array([1.0]), np.array([2.0]), scalars, window_w_per_k=40.0)

    # radiant part 0.5 · 1 kW + 2 kW = 2.5 kW; A_m/A_t = 250/450; H_tr,w/(9.1 · A_t) = 40/4095
    assert air == pytest.approx([0.5])
    assert mass == pytest.approx([2.5 * 250 / 450])
    assert surface == pytest.approx([2.5 * (1 - 250 / 450 - 40 / 4095)])


def test_node_gains_take_the_irradiance_on_each_surface_from_pvlib(week_weather):
    building = box()
    internal_kw = pd.Series(0.4, index=week_weather.index)

    gains = node_gains(building, week_weather, internal_kw)

    frame, sun = week_weather.frame, week_weather.sun
    planes = [(90, 180), (90, 270), (90, 180), (90, 270), (0, 180), (180, 180)]
    irradiance = np.column_stack(
        [
            pvlib.irradiance.get_total_irradiance(
                tilt,
                azimuth,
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
            for tilt, azimuth in planes
        ]
    )
    solar_kw = solar_gains_kw(building.surfaces, 0.6, irradiance)
    expected = distribute(internal_kw.to_numpy(), solar_kw, thermal_scalars(building), window_w_per_k=40.0)
    assert gains.air_kw.index.equals(week_weather.index)
    for got, want in zip((gains.air_kw, gains.mass_kw, gains.surface_kw), expected, strict=True):
        np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-12, atol=1e-12)
    assert gains.mass_kw.max() > 1.0


def test_the_sun_reaches_the_gains_around_noon_and_not_at_night(week_weather):
    gains = node_gains(box(), week_weather, pd.Series(0.0, index=week_weather.index))

    solar = gains.mass_kw + gains.surface_kw
    assert solar.at_time("11:30").mean() > 1.0
    assert solar.at_time("23:30").max() < 0.0


def test_the_internal_gain_must_lie_on_the_weather_axis(week_weather):
    shifted = pd.Series(0.4, index=week_weather.index + pd.Timedelta(hours=1))
    broken = pd.Series(np.nan, index=week_weather.index)

    with pytest.raises(InputError, match="time axis"):
        node_gains(box(), week_weather, shifted)
    with pytest.raises(InputError, match="not finite"):
        node_gains(box(), week_weather, broken)


def test_node_gains_leave_their_inputs_untouched(week_weather):
    internal_kw = pd.Series(0.4, index=week_weather.index)
    before = week_weather.frame.copy(), internal_kw.copy()

    node_gains(box(), week_weather, internal_kw)

    pd.testing.assert_frame_equal(week_weather.frame, before[0])
    pd.testing.assert_series_equal(internal_kw, before[1])
