"""The description of one building that buildingkit computes from: its envelope surfaces and physics scalars, as the
object type generator writes them (D17), checked at the boundary (CP7)."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from buildingkit.errors import raise_on_problems
from buildingkit.mass_classes import MASS_CLASSES

FloatArray = npt.NDArray[np.float64]

#: The envelope elements of a surface. Windows sit in the walls; floors face the ground.
ELEMENTS = ("wall", "roof", "floor", "window")
SURFACE_COLUMNS = ("element", "area_m2", "tilt_deg", "azimuth_deg", "u_value_w_per_m2k", "pv_kwp")
PHYSICS_FIELDS = (
    "heated_area_m2",
    "g_value_factor",
    "thermal_mass_class",
    "transmission_w_per_k",
    "ventilation_w_per_k",
    "supply_temperature_c",
)
MAX_TILT_DEG = 180.0
FULL_CIRCLE_DEG = 360.0


@dataclass(frozen=True, eq=False)
class Surfaces:
    """The envelope surfaces of one building, one entry per surface.

    Area (m²), tilt from the horizontal (0 = facing up, 90 = vertical, 180 = facing down), azimuth clockwise from north
    (180 = south; NaN where a roof or floor is horizontal), U-value (W/m²K) and the PV capacity on it (kWp). The arrays
    are read-only copies.
    """

    element: npt.NDArray[np.str_]
    area_m2: FloatArray
    tilt_deg: FloatArray
    azimuth_deg: FloatArray
    u_value_w_per_m2k: FloatArray
    pv_kwp: FloatArray

    def __post_init__(self) -> None:
        for name in SURFACE_COLUMNS:
            values = np.array(getattr(self, name), dtype=np.str_ if name == "element" else np.float64)
            values.flags.writeable = False
            object.__setattr__(self, name, values)
        raise_on_problems(_surface_problems(self))

    def __len__(self) -> int:
        return len(self.element)

    def conductance_w_per_k(self, element: str) -> float:
        """Σ U·A over the surfaces of `element` (W/K)."""
        of_element = self.element == element
        return float(np.sum(self.u_value_w_per_m2k[of_element] * self.area_m2[of_element]))


@dataclass(frozen=True, eq=False)
class BuildingDescription:
    """One building as buildingkit sees it.

    The heated floor area (m²), the g-value of the glazing at normal incidence, the DIN EN ISO 13790 mass class,
    the transmission heat loss H_T (W/K) the building is to lose between indoor air and outside, the ventilation heat
    loss H_V (W/K), the supply temperature of the heating (°C) and the envelope surfaces.
    """

    heated_area_m2: float
    g_value_factor: float
    thermal_mass_class: str
    transmission_w_per_k: float
    ventilation_w_per_k: float
    supply_temperature_c: float
    surfaces: Surfaces

    def __post_init__(self) -> None:
        raise_on_problems(_building_problems(self))

    @classmethod
    def from_tables(cls, physics: Mapping[str, object], surfaces: pd.DataFrame) -> "BuildingDescription":
        """The building of one row of the building physics and its rows of the envelope surfaces.

        The columns are named as in simuflex's schemas BUILDING_PHYSICS and ENVELOPE_SURFACES; other columns are
        ignored.
        """
        missing = [f"physics: missing {name}" for name in PHYSICS_FIELDS if name not in physics]
        missing += [f"surfaces: missing column {name}" for name in SURFACE_COLUMNS if name not in surfaces.columns]
        raise_on_problems(missing)
        return cls(
            heated_area_m2=_number(physics["heated_area_m2"]),
            g_value_factor=_number(physics["g_value_factor"]),
            thermal_mass_class=str(physics["thermal_mass_class"]),
            transmission_w_per_k=_number(physics["transmission_w_per_k"]),
            ventilation_w_per_k=_number(physics["ventilation_w_per_k"]),
            supply_temperature_c=_number(physics["supply_temperature_c"]),
            surfaces=Surfaces(**{name: surfaces[name].to_numpy() for name in SURFACE_COLUMNS}),
        )


def _number(value: object) -> float:
    return float(value) if isinstance(value, int | float | np.number) else float("nan")


def _building_problems(building: BuildingDescription) -> list[str]:
    checks = {
        "heated_area_m2 is not positive": building.heated_area_m2 > 0,
        "g_value_factor is outside [0, 1]": 0 <= building.g_value_factor <= 1,
        f"thermal_mass_class {building.thermal_mass_class!r} is none of {list(MASS_CLASSES)}": (
            building.thermal_mass_class in MASS_CLASSES
        ),
        "transmission_w_per_k is not positive": building.transmission_w_per_k > 0,
        "ventilation_w_per_k is negative": building.ventilation_w_per_k >= 0,
        "supply_temperature_c is not finite": np.isfinite(building.supply_temperature_c),
        "the surfaces carry no transmission": sum(map(building.surfaces.conductance_w_per_k, ELEMENTS)) > 0,
    }
    return [f"building: {problem}" for problem, ok in checks.items() if not ok]


def _surface_problems(surfaces: Surfaces) -> list[str]:
    tilt, azimuth = surfaces.tilt_deg, surfaces.azimuth_deg
    is_vertical_element = np.isin(surfaces.element, ("wall", "window"))
    checks = {
        f"element none of {list(ELEMENTS)}": ~np.isin(surfaces.element, ELEMENTS),
        "area not positive": ~(surfaces.area_m2 > 0),
        "tilt outside [0, 180] deg": ~((tilt >= 0) & (tilt <= MAX_TILT_DEG)),
        "azimuth outside [0, 360) deg": ~(np.isnan(azimuth) | ((azimuth >= 0) & (azimuth < FULL_CIRCLE_DEG))),
        "wall or window without azimuth": is_vertical_element & np.isnan(azimuth),
        "U-value negative or not finite": ~(surfaces.u_value_w_per_m2k >= 0) | ~np.isfinite(surfaces.u_value_w_per_m2k),
        "pv_kwp negative or not finite": ~(surfaces.pv_kwp >= 0) | ~np.isfinite(surfaces.pv_kwp),
        "PV on a surface that is no roof": (surfaces.pv_kwp > 0) & (surfaces.element != "roof"),
    }
    return [
        f"surfaces {np.flatnonzero(failing).tolist()[:5]}: {problem}"
        for problem, failing in checks.items()
        if failing.any()
    ]
