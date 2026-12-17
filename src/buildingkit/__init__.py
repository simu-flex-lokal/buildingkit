"""Weather-dependent physics of one building: the scalars and node gains of its 5R1C thermal model, the yield of its
rooftop PV, of PV modules in any plane and of a solar thermal collector, and the COP of its heat pump."""

from buildingkit.description import BuildingDescription, Surfaces
from buildingkit.errors import BuildingkitError, InputError
from buildingkit.gains import NodeGains, node_gains
from buildingkit.heat_pump import heat_pump_cop
from buildingkit.pv import pv_yield_kw, pv_yield_kw_per_kwp
from buildingkit.solar_thermal import solar_thermal_yield_kw_per_m2
from buildingkit.thermal import ThermalScalars, thermal_scalars
from buildingkit.weather import Weather

__all__ = [
    "BuildingDescription",
    "BuildingkitError",
    "InputError",
    "NodeGains",
    "Surfaces",
    "Weather",
    "ThermalScalars",
    "heat_pump_cop",
    "node_gains",
    "pv_yield_kw",
    "pv_yield_kw_per_kwp",
    "solar_thermal_yield_kw_per_m2",
    "thermal_scalars",
]
