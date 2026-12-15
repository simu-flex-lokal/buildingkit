"""The coefficient of performance of an air-source heat pump: a fixed share of the Carnot COP (as in tsib)."""

import numpy as np
import pandas as pd

from buildingkit.errors import raise_on_problems

#: The heat pump reaches this share of the Carnot COP (Lauinger 2016, as in tsib).
CARNOT_SHARE = 0.45
#: The COP never exceeds this value (tsib).
MAX_COP_RATIO = 7.0
#: Below this outdoor temperature the heat pump is off and its COP 0 (tsib).
CUT_OFF_TEMPERATURE_C = -20.0
KELVIN_OFFSET_K = 273.15


def heat_pump_cop(temperature_c: pd.Series, supply_temperature_c: float) -> pd.Series:
    """The COP at each step from the source (outdoor) temperature and the supply temperature (°C).

    COP = CARNOT_SHARE·T_sup / (T_sup − T_source) in kelvin, capped at MAX_COP_RATIO, which is also the COP where the
    source is as warm as the supply or warmer; 0 below CUT_OFF_TEMPERATURE_C.
    """
    raise_on_problems([] if np.isfinite(supply_temperature_c) else ["supply temperature: not finite"])
    source_c = temperature_c.to_numpy(dtype=np.float64)
    lift_k = supply_temperature_c - source_c
    carnot = (supply_temperature_c + KELVIN_OFFSET_K) / np.where(lift_k > 0, lift_k, 1.0)
    cop = np.where(lift_k > 0, np.minimum(CARNOT_SHARE * carnot, MAX_COP_RATIO), MAX_COP_RATIO)
    return pd.Series(np.where(source_c < CUT_OFF_TEMPERATURE_C, 0.0, cop), index=temperature_c.index)
