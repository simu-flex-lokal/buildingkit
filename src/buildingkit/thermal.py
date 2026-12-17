"""The scalars of a building's 5R1C thermal model per DIN EN ISO 13790:2008 in the formulation of Schuetz et al. 2017.

Symbols as in the norm: A_f the heated floor area, A_m the effective mass area and A_t the area of all indoor
surfaces (section 7.2.2.2, eq. 9; section 12.2.2, eq. 64), H_is = h_is·A_t, H_ms = h_ms·A_m, C_m from table 12.
The opaque elements hang off the mass node and the windows off the surface node, as in esmkit's thermal model. Seen
from the indoor air, the transmission path is therefore H_is in series with the windows, parallel to H_ms in series
with the opaque elements; one common factor on the transmission elements makes that path conduct the building's H_T.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from buildingkit.description import BuildingDescription
from buildingkit.mass_classes import MASS_CLASSES

#: h_is, heat transfer between indoor surfaces and air, W/m²K (DIN EN ISO 13790, 7.2.2.2).
SURFACE_AIR_W_PER_M2K = 3.45
#: λ_at = A_t / A_f, the area of all indoor surfaces per heated floor area (DIN EN ISO 13790, 7.2.2.2).
SURFACE_AREA_RATIO = 4.5
#: h_ms, heat transfer between mass and indoor surfaces, W/m²K (DIN EN ISO 13790, 12.2.2).
MASS_SURFACE_W_PER_M2K = 9.1
#: H_is is at least this multiple of H_T; where the heated area is too small for it, the model's surfaces grow
#: (legacy `MIN_SURFACE_COUPLING`).
MIN_SURFACE_COUPLING_RATIO = 2.0
TRANSMISSION_ELEMENTS = ("wall", "roof", "floor", "window")
OPAQUE_ELEMENTS = ("wall", "roof", "floor")
W_PER_KW = 1000.0
J_PER_KWH = 3.6e6


@dataclass(frozen=True)
class ThermalScalars:
    """The scalars of the 5R1C thermal model.

    `coupling_area_m2` is the floor area the model's surfaces scale with: A_f, raised where H_is would not reach
    MIN_SURFACE_COUPLING_RATIO·H_T. From it A_m (`mass_area_m2`) and A_t (`surface_area_m2`), H_ms
    (`mass_surface_kw_per_k`), H_is (`surface_air_kw_per_k`) and C_m (`heat_capacity_kwh_per_k`). H_door
    (`door_kw_per_k`) is 0: the LOD2 envelope has no doors. `element_kw_per_k` holds the conductance of each
    transmission element, raised by `series_factor`, and of the ventilation (H_V).
    """

    coupling_area_m2: float
    mass_area_m2: float
    surface_area_m2: float
    mass_surface_kw_per_k: float
    surface_air_kw_per_k: float
    door_kw_per_k: float
    heat_capacity_kwh_per_k: float
    element_kw_per_k: Mapping[str, float]
    series_factor: float


def thermal_scalars(building: BuildingDescription) -> ThermalScalars:
    """The 5R1C scalars of `building` (kW/K, kWh/K, m²)."""
    mass = MASS_CLASSES[building.thermal_mass_class]
    min_area_m2 = (
        MIN_SURFACE_COUPLING_RATIO * building.transmission_w_per_k / (SURFACE_AIR_W_PER_M2K * SURFACE_AREA_RATIO)
    )
    area_m2 = max(building.heated_area_m2, min_area_m2)
    mass_area_m2 = mass.mass_area_ratio * area_m2
    surface_area_m2 = SURFACE_AREA_RATIO * area_m2
    mass_surface_kw_per_k = MASS_SURFACE_W_PER_M2K * mass_area_m2 / W_PER_KW
    surface_air_kw_per_k = SURFACE_AIR_W_PER_M2K * surface_area_m2 / W_PER_KW
    conductance_kw_per_k = {
        element: building.surfaces.conductance_w_per_k(element) / W_PER_KW for element in TRANSMISSION_ELEMENTS
    }
    factor = series_factor(
        window_kw_per_k=conductance_kw_per_k["window"],
        opaque_kw_per_k=sum(conductance_kw_per_k[element] for element in OPAQUE_ELEMENTS),
        mass_surface_kw_per_k=mass_surface_kw_per_k,
        surface_air_kw_per_k=surface_air_kw_per_k,
        transmission_kw_per_k=building.transmission_w_per_k / W_PER_KW,
    )
    elements = {element: value * factor for element, value in conductance_kw_per_k.items()}
    elements["ventilation"] = building.ventilation_w_per_k / W_PER_KW
    return ThermalScalars(
        coupling_area_m2=area_m2,
        mass_area_m2=mass_area_m2,
        surface_area_m2=surface_area_m2,
        mass_surface_kw_per_k=mass_surface_kw_per_k,
        surface_air_kw_per_k=surface_air_kw_per_k,
        door_kw_per_k=0.0,
        heat_capacity_kwh_per_k=mass.heat_capacity_j_per_m2k * area_m2 / J_PER_KWH,
        element_kw_per_k=MappingProxyType(elements),
        series_factor=factor,
    )


def series_factor(
    *,
    window_kw_per_k: float,
    opaque_kw_per_k: float,
    mass_surface_kw_per_k: float,
    surface_air_kw_per_k: float,
    transmission_kw_per_k: float,
) -> float:
    """The factor f on windows and opaque elements that makes the model's steady path from air to outside conduct
    `transmission_kw_per_k`: H_is ⊕ (f·H_w ∥ (H_ms ⊕ f·H_op)) = H_T, with ⊕ in series and ∥ in parallel.

    Needs H_is > H_T, and H_ms beyond the conductance behind H_is when there are no windows.
    """
    behind = 1.0 / (1.0 / transmission_kw_per_k - 1.0 / surface_air_kw_per_k)
    # f·H_w + H_ms·f·H_op / (H_ms + f·H_op) = behind, a quadratic in f with one positive root
    a = window_kw_per_k * opaque_kw_per_k
    b = mass_surface_kw_per_k * (window_kw_per_k + opaque_kw_per_k) - behind * opaque_kw_per_k
    c = -behind * mass_surface_kw_per_k
    if a == 0:
        return -c / b
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
