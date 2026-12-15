"""The thermal mass classes of DIN EN ISO 13790:2008, table 12: effective mass area and internal heat capacity."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class MassClass:
    """Effective mass area A_m and internal heat capacity C_m of a class, both per m² of heated floor area."""

    mass_area_ratio: float
    heat_capacity_j_per_m2k: float


#: DIN EN ISO 13790:2008, table 12.
MASS_CLASSES: Mapping[str, MassClass] = MappingProxyType(
    {
        "very light": MassClass(2.5, 80_000.0),
        "light": MassClass(2.5, 110_000.0),
        "medium": MassClass(2.5, 165_000.0),
        "heavy": MassClass(3.0, 260_000.0),
        "very heavy": MassClass(3.5, 370_000.0),
    }
)
