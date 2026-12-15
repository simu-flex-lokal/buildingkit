"""Rooftop PV and PV in any plane against pvlib's Sandia chain called directly, and plausible annual yields for
Reichshof."""

import numpy as np
import pandas as pd
import pvlib
import pytest
from conftest import box, box_surfaces

from buildingkit import InputError, pv_yield_kw, pv_yield_kw_per_kwp
from buildingkit.solar import CEC_INVERTER, SANDIA_MODULE, plane_irradiance


def pitched_roofs(*roofs: tuple[float, float, float]):
    """The box with its roof replaced by roofs of (tilt_deg, azimuth_deg, pv_kwp), 40 m² each."""
    count = len(roofs)
    walls = box_surfaces()
    keep = walls.element != "roof"
    tilt, azimuth, kwp = (np.array(values, dtype=float) for values in zip(*roofs, strict=True))
    surfaces = type(walls)(
        element=np.concatenate([walls.element[keep], ["roof"] * count]),
        area_m2=np.concatenate([walls.area_m2[keep], np.full(count, 40.0)]),
        tilt_deg=np.concatenate([walls.tilt_deg[keep], tilt]),
        azimuth_deg=np.concatenate([walls.azimuth_deg[keep], azimuth]),
        u_value_w_per_m2k=np.concatenate([walls.u_value_w_per_m2k[keep], np.full(count, 0.3)]),
        pv_kwp=np.concatenate([walls.pv_kwp[keep], kwp]),
    )
    return box(surfaces=surfaces)


def sandia_kw_per_kwp(weather, tilt_deg: float, azimuth_deg: float) -> pd.Series:
    """pvlib's chain as its documentation composes it, with the module and inverter buildingkit names."""
    frame, sun = weather.frame, weather.sun
    total = pvlib.irradiance.get_total_irradiance(
        tilt_deg,
        azimuth_deg,
        sun.apparent_zenith_deg,
        sun.azimuth_deg,
        frame["dni_w_per_m2"],
        frame["ghi_w_per_m2"],
        frame["dhi_w_per_m2"],
        dni_extra=sun.extraterrestrial_w_per_m2,
        airmass=sun.relative_airmass_ratio,
        albedo=0.2,
        model="perez",
    ).fillna(0.0)
    aoi = pvlib.irradiance.aoi(tilt_deg, azimuth_deg, sun.apparent_zenith_deg, sun.azimuth_deg)
    module = pvlib.pvsystem.retrieve_sam("SandiaMod")[SANDIA_MODULE]
    inverter = pvlib.pvsystem.retrieve_sam("cecinverter")[CEC_INVERTER]
    cell = pvlib.temperature.sapm_cell(
        total["poa_global"],
        frame["temperature_c"],
        frame["wind_speed_m_per_s"],
        **pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"],
    )
    absolute = pvlib.atmosphere.get_absolute_airmass(sun.relative_airmass_ratio)
    effective = pvlib.pvsystem.sapm_effective_irradiance(
        total["poa_direct"], total["poa_diffuse"], absolute, aoi, module
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        dc = pvlib.pvsystem.sapm(effective, cell, module)
        ac = pvlib.inverter.sandia(dc["v_mp"], dc["p_mp"], inverter)
    return (ac / (module["Impo"] * module["Vmpo"])).fillna(0.0).clip(lower=0.0)


def test_a_pitched_roof_yields_what_pvlib_gives_for_its_plane_less_ten_percent(week_weather):
    yield_kw = pv_yield_kw(pitched_roofs((35.0, 180.0, 5.0)), week_weather)

    expected = 5.0 * 0.9 * sandia_kw_per_kwp(week_weather, 35.0, 180.0)
    np.testing.assert_allclose(yield_kw.to_numpy(), expected.to_numpy(), rtol=1e-9, atol=1e-12)
    assert yield_kw.index.equals(week_weather.index)
    assert yield_kw.max() > 2.0


def test_a_flat_roof_carries_racks_at_30_degrees_facing_south_with_twenty_percent_losses(week_weather):
    building = box(surfaces=box_surfaces(pv_kwp=np.array([0, 0, 0, 0, 4.0, 0])))

    expected = 4.0 * 0.8 * sandia_kw_per_kwp(week_weather, 30.0, 180.0)
    np.testing.assert_allclose(
        pv_yield_kw(building, week_weather).to_numpy(), expected.to_numpy(), rtol=1e-9, atol=1e-12
    )


def test_the_roofs_add_up(week_weather):
    both = pv_yield_kw(pitched_roofs((35.0, 90.0, 3.0), (35.0, 270.0, 2.0)), week_weather)
    east = pv_yield_kw(pitched_roofs((35.0, 90.0, 3.0), (35.0, 270.0, 0.0)), week_weather)
    west = pv_yield_kw(pitched_roofs((35.0, 90.0, 0.0), (35.0, 270.0, 2.0)), week_weather)

    np.testing.assert_allclose(both.to_numpy(), (east + west).to_numpy(), rtol=1e-12, atol=1e-12)
    assert east.idxmax().hour < west.idxmax().hour


def test_a_building_without_pv_yields_nothing(week_weather):
    assert (pv_yield_kw(box(), week_weather) == 0.0).all()


def test_a_south_roof_in_reichshof_yields_a_plausible_year(year_weather):
    annual_kwh_per_kwp = pv_yield_kw(pitched_roofs((35.0, 180.0, 1.0)), year_weather).sum()
    plane = plane_irradiance(year_weather.sun, year_weather.horizontal, np.array([35.0]), np.array([180.0]))
    performance_ratio = annual_kwh_per_kwp / (plane.global_w_per_m2.sum() / 1000)

    # Rooftop systems reach a performance ratio of about 0.75-0.90. The year is sunny: ERA5 gives 1230 kWh/m² GHI
    # for Reichshof in 2025 against a long-term mean near 1050, for which PVGIS gives about 1000 kWh/kWp.
    assert 0.75 < performance_ratio < 0.90
    assert 1000.0 < annual_kwh_per_kwp < 1350.0


def test_modules_in_a_plane_yield_what_pvlib_gives_for_it_less_ten_percent(week_weather):
    yield_kw_per_kwp = pv_yield_kw_per_kwp(week_weather, 90.0, 180.0)

    expected = 0.9 * sandia_kw_per_kwp(week_weather, 90.0, 180.0)
    np.testing.assert_allclose(yield_kw_per_kwp.to_numpy(), expected.to_numpy(), rtol=1e-9, atol=1e-12)
    assert yield_kw_per_kwp.index.equals(week_weather.index)
    assert yield_kw_per_kwp.max() > 0.3


def test_a_plane_yields_per_kwp_what_a_pitched_roof_of_one_kwp_in_it_yields(week_weather):
    roof_kw = pv_yield_kw(pitched_roofs((35.0, 135.0, 1.0)), week_weather)

    np.testing.assert_allclose(
        pv_yield_kw_per_kwp(week_weather, 35.0, 135.0).to_numpy(), roof_kw.to_numpy(), rtol=1e-12, atol=1e-12
    )


def test_a_plane_outside_the_angle_ranges_is_refused(week_weather):
    with pytest.raises(InputError) as raised:
        pv_yield_kw_per_kwp(week_weather, 190.0, -10.0)

    assert raised.value.problems == ("tilt_deg 190.0 is not in [0, 180]", "azimuth_deg -10.0 is not in [0, 360]")


def test_a_south_facade_in_reichshof_yields_a_plausible_share_of_the_south_roof(year_weather):
    facade_kwh_per_kwp = pv_yield_kw_per_kwp(year_weather, 90.0, 180.0).sum()
    roof_kwh_per_kwp = pv_yield_kw_per_kwp(year_weather, 35.0, 180.0).sum()

    # In Germany a south facade receives about 70-75 % of the irradiance on a south roof at the best tilt.
    assert 0.65 < facade_kwh_per_kwp / roof_kwh_per_kwp < 0.80
