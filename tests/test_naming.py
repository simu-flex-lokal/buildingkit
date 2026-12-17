"""The naming rule of CP3 on buildingkit's numbers: every float constant, dataclass field and function parameter
carries its unit as a suffix, or `_factor`, `_share`, `_ratio` where it has none; booleans start with is_ or has_."""

import dataclasses
import inspect
import re
import typing

import numpy as np
import pandas as pd

import buildingkit
from buildingkit import description, gains, heat_pump, mass_classes, pv, solar, solar_thermal, thermal, weather

MODULES = (description, gains, heat_pump, mass_classes, pv, solar, solar_thermal, weather, thermal)
UNITS = (
    "m2",
    "deg",
    "c",
    "k",
    "kw",
    "kwh",
    "kwp",
    "kw_per_kwp",
    "w_per_k",
    "kw_per_k",
    "kwh_per_k",
    "w_per_m2",
    "w_per_m2k",
    "w_per_m2k2",
    "m2k_per_w",
    "j_per_m2k",
    "m_per_s",
    "factor",
    "share",
    "ratio",
)
SUFFIX = re.compile(rf"_({'|'.join(UNITS)})$", re.IGNORECASE)
#: Unit conversions, named by the units they convert.
CONVERSIONS = {"W_PER_KW", "J_PER_KWH"}
#: The other numbers: the module and inverter names of pvlib's libraries are strings.
NUMERIC = (float, np.float64, pd.Series, np.ndarray)


def numeric(annotation: object) -> bool:
    origin = typing.get_origin(annotation) or annotation
    return isinstance(origin, type) and issubclass(origin, NUMERIC)


def float_constants() -> list[str]:
    return [
        f"{module.__name__}.{name}"
        for module in MODULES
        for name, value in vars(module).items()
        if name.isupper() and isinstance(value, float) and name not in CONVERSIONS
    ]


def dataclass_fields() -> list[str]:
    return [
        f"{cls.__name__}.{field.name}"
        for module in MODULES
        for cls in vars(module).values()
        if dataclasses.is_dataclass(cls) and cls.__module__ == module.__name__
        for field in dataclasses.fields(cls)
        if numeric(typing.get_type_hints(cls)[field.name])
    ]


def function_parameters() -> list[str]:
    return [
        f"{name}({parameter})"
        for name in buildingkit.__all__
        if inspect.isfunction(function := getattr(buildingkit, name))
        for parameter, annotation in typing.get_type_hints(function).items()
        if parameter != "return" and numeric(annotation)
    ]


def test_every_number_carries_its_unit():
    names = float_constants() + dataclass_fields() + function_parameters()
    assert len(names) > 40
    assert [name for name in names if not SUFFIX.search(name.split("(")[-1].rstrip(")"))] == []
