"""The 5R1C scalars against hand-computed values of DIN EN ISO 13790 and the steady state of the 5R1C network."""

import numpy as np
import pytest
from conftest import box, box_surfaces

from buildingkit import thermal_scalars
from buildingkit.thermal import series_factor


def steady_transmission_kw_per_k(scalars) -> float:
    """The conductance from air to outside through H_is, the windows, H_ms and the opaque elements, by nodal
    analysis of the network with the air at 1 K and outside at 0 K (unknowns: surface and mass temperature)."""
    h = scalars.element_kw_per_k
    window, opaque = h["window"], h["wall"] + h["roof"] + h["floor"]
    h_is, h_ms = scalars.surface_air_kw_per_k, scalars.mass_surface_kw_per_k
    matrix = np.array([[h_is + window + h_ms, -h_ms], [-h_ms, h_ms + opaque]])
    surface_k, _ = np.linalg.solve(matrix, np.array([h_is, 0.0]))
    return h_is * (1.0 - surface_k)


def test_the_scalars_of_a_medium_building_follow_the_norm():
    scalars = thermal_scalars(box())

    # A_f 100 m²: A_m = 2.5·A_f, A_t = 4.5·A_f, H_ms = 9.1·A_m, H_is = 3.45·A_t, C_m = 165 kJ/m²K·A_f
    assert scalars.coupling_area_m2 == 100.0
    assert scalars.mass_area_m2 == pytest.approx(250.0)
    assert scalars.surface_area_m2 == pytest.approx(450.0)
    assert scalars.mass_surface_kw_per_k == pytest.approx(2.275)
    assert scalars.surface_air_kw_per_k == pytest.approx(1.5525)
    assert scalars.heat_capacity_kwh_per_k == pytest.approx(4.583333, rel=1e-6)
    assert scalars.door_kw_per_k == 0.0
    assert scalars.element_kw_per_k["ventilation"] == pytest.approx(0.05)


def test_the_series_factor_makes_the_network_conduct_the_transmission_heat_loss():
    scalars = thermal_scalars(box())

    assert scalars.series_factor == pytest.approx(1.16553, rel=1e-5)
    assert steady_transmission_kw_per_k(scalars) == pytest.approx(0.160, rel=1e-12)
    raised = {
        element: scalars.element_kw_per_k[element] / scalars.series_factor
        for element in ("wall", "roof", "floor", "window")
    }
    assert raised == pytest.approx({"wall": 0.05, "roof": 0.03, "floor": 0.04, "window": 0.04})


def test_a_transmission_heat_loss_other_than_the_surfaces_sum_is_met_as_well():
    scalars = thermal_scalars(box(transmission_w_per_k=200.0))

    assert steady_transmission_kw_per_k(scalars) == pytest.approx(0.200, rel=1e-12)


def test_without_windows_the_opaque_path_alone_carries_it():
    surfaces = box_surfaces(u_value_w_per_m2k=np.array([0.5, 0.5, 0.0, 0.0, 0.3, 0.4]))
    scalars = thermal_scalars(box(surfaces=surfaces, transmission_w_per_k=120.0))

    assert scalars.element_kw_per_k["window"] == 0.0
    assert steady_transmission_kw_per_k(scalars) == pytest.approx(0.120, rel=1e-12)


def test_with_windows_only_the_factor_is_the_window_share_of_the_path():
    factor = series_factor(
        window_kw_per_k=0.1,
        opaque_kw_per_k=0.0,
        mass_surface_kw_per_k=2.0,
        surface_air_kw_per_k=1.0,
        transmission_kw_per_k=0.1,
    )
    # 1 / (1/1.0 + 1/(f·0.1)) = 0.1  =>  f·0.1 = 1/9
    assert factor == pytest.approx(10 / 9)


def test_a_small_heated_area_raises_the_surfaces_to_twice_the_transmission():
    scalars = thermal_scalars(box(heated_area_m2=10.0))

    # 2·160 W/K / (3.45 W/m²K · 4.5) = 20.612 m²
    assert scalars.coupling_area_m2 == pytest.approx(20.6119, rel=1e-5)
    assert scalars.surface_air_kw_per_k == pytest.approx(0.320)
    assert scalars.heat_capacity_kwh_per_k == pytest.approx(165_000 * 20.6119 / 3.6e6, rel=1e-5)
    assert steady_transmission_kw_per_k(scalars) == pytest.approx(0.160, rel=1e-12)


@pytest.mark.parametrize(
    ("mass_class", "mass_area_m2", "capacity_kwh_per_k"),
    [
        ("very light", 250.0, 80_000 / 36_000),
        ("heavy", 300.0, 260_000 / 36_000),
        ("very heavy", 350.0, 370_000 / 36_000),
    ],
)
def test_the_mass_class_sets_mass_area_and_capacity(mass_class, mass_area_m2, capacity_kwh_per_k):
    scalars = thermal_scalars(box(thermal_mass_class=mass_class))

    assert scalars.mass_area_m2 == pytest.approx(mass_area_m2)
    assert scalars.heat_capacity_kwh_per_k == pytest.approx(capacity_kwh_per_k)
    assert steady_transmission_kw_per_k(scalars) == pytest.approx(0.160, rel=1e-12)
