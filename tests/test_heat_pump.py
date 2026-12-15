"""The COP against the Carnot formula by hand."""

import pandas as pd
import pytest

from buildingkit import InputError, heat_pump_cop


def test_the_cop_is_a_share_of_the_carnot_cop_capped_and_cut_off():
    outdoor_c = pd.Series([0.0, -10.0, 30.0, 35.0, 40.0, -20.0, -25.0])

    cop = heat_pump_cop(outdoor_c, supply_temperature_c=35.0)

    assert cop.tolist() == pytest.approx(
        [
            0.45 * 308.15 / 35,  # 3.962
            0.45 * 308.15 / 45,  # 3.082
            7.0,  # Carnot share 27.7, capped
            7.0,  # no lift
            7.0,  # source warmer than the supply
            0.45 * 308.15 / 55,  # at the cut-off still running
            0.0,  # below it off
        ]
    )
    assert cop.index.equals(outdoor_c.index)


def test_a_higher_supply_temperature_lowers_the_cop():
    outdoor_c = pd.Series([2.0])

    assert heat_pump_cop(outdoor_c, 55.0).iloc[0] == pytest.approx(0.45 * 328.15 / 53)
    assert heat_pump_cop(outdoor_c, 55.0).iloc[0] < heat_pump_cop(outdoor_c, 35.0).iloc[0]


def test_the_supply_temperature_must_be_finite():
    with pytest.raises(InputError, match="supply temperature"):
        heat_pump_cop(pd.Series([0.0]), float("nan"))
