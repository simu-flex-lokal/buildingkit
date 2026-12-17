# buildingkit

The weather-dependent physics of one building, computed from the building description the object type generator
writes: the scalars and node gains of its 5R1C thermal model (DIN EN ISO 13790), the AC power of its rooftop PV,
the heat of a solar thermal collector and the COP of its heat pump. buildingkit knows no tool, reads no file and
opens no connection: its caller passes every input, and every function returns data.

It is the building tool of the SIMU-FLEX LOKAL pipeline; the orchestrator `simuflex` calls it per building and hands
the results to the energy system model (`esmkit`). The physics was ported from
[tsib](https://github.com/simu-flex-lokal/tsib) at commit `bcfe842` (`tsib/envelope/`, `tsib/renewables/`).

## Use

```python
import buildingkit as bk

building = bk.BuildingDescription.from_tables(physics_row, surface_rows)  # one building of the generator's tables
weather = bk.Weather(frame, latitude_deg=50.93, longitude_deg=7.71)      # UTC index, see below

scalars = bk.thermal_scalars(building)             # H_ms, H_is, C_m, H per element (kW/K, kWh/K)
gains = bk.node_gains(building, weather, internal_heat_gain_kw)  # φ_ia, φ_m, φ_st (kW)
pv = bk.pv_yield_kw(building, weather)             # AC power of the rooftop PV (kW)
balcony = bk.pv_yield_kw_per_kwp(weather, tilt_deg=90.0, azimuth_deg=180.0)  # modules in one plane (kW/kWp)
cop = bk.heat_pump_cop(weather.temperature_c, building.supply_temperature_c)
heat = bk.solar_thermal_yield_kw_per_m2(weather, tilt_deg=45.0, azimuth_deg=180.0)
```

- **Building.** `physics_row` holds `heated_area_m2`, `g_value_factor`, `thermal_mass_class`,
  `transmission_w_per_k` (H_T), `ventilation_w_per_k` (H_V) and `supply_temperature_c`; `surface_rows` one row per
  envelope surface with `element` (wall, roof, floor, window), `area_m2`, `tilt_deg`, `azimuth_deg`,
  `u_value_w_per_m2k` and `pv_kwp`. The names are those of simuflex's schemas `BUILDING_PHYSICS` and
  `ENVELOPE_SURFACES`; further columns are ignored.
- **Weather.** `frame` holds `ghi_w_per_m2`, `dni_w_per_m2`, `dhi_w_per_m2`, `temperature_c` and
  `wind_speed_m_per_s` on a tz-aware UTC `DatetimeIndex`. The sun is placed at the index stamps, so a mean over an
  interval is stamped at the interval's middle. The solar position is computed once per `Weather`.
- **Angles.** Tilt from the horizontal (90 = vertical, 180 = facing down), azimuth clockwise from north
  (180 = south).
- **Errors.** Every input is checked at the boundary; `InputError.problems` lists every problem at once.

## The physics

**Thermal scalars** (DIN EN ISO 13790:2008, 7.2.2.2, 12.2.2, table 12). A_m and C_m from the mass class,
A_t = 4.5·A_f, H_ms = 9.1 W/m²K·A_m, H_is = 3.45 W/m²K·A_t. The opaque elements hang off the mass node and the
windows off the surface node, as in esmkit's thermal model, so the air reaches them only through H_is (and H_ms).
One common factor (`series_factor`) raises walls, roofs, floors and windows until the model's steady path from air
to outside conducts the building's H_T. Where H_is would fall below twice H_T, the model's surfaces grow with an enlarged
coupling area (`coupling_area_m2`). The LOD2 envelope has no doors: H_door is 0.

**Node gains** (DIN EN ISO 13790, 11.3 and annex C; Schuetz et al. 2017, eqs. 13–16). The irradiance on every
surface with Perez's sky model, solar gains through windows (F_sh 0.6, F_F 0.3, F_w 0.9, g from the building) and
on walls and roofs (α 0.6, R_se 0.04 m²K/W; F_sh 0.6 and 0.8) less the long-wave radiation to the sky
(h_r 4.5 W/m²K, Δθ_er 11 K, F_r = (1 + cos tilt)/2). Then φ_ia = 0.5·φ_int, φ_m = A_m/A_t·(0.5·φ_int + φ_sol),
φ_st = (1 − A_m/A_t − H_tr,w/(9.1·A_t))·(0.5·φ_int + φ_sol).

**PV.** Per roof surface with `pv_kwp`, pvlib's Sandia module model (Hanwha HSL60P6-PA-4-250T) behind the CEC
micro inverter ABB MICRO-0.25-I-OUTD-US-208, SAPM cell temperature, 10 % losses. A flat roof (tilt ≤ 10°) carries
racks at 30° facing south with 20 % losses. `pv_yield_kw_per_kwp` gives the same chain for modules in any one plane,
such as balcony PV, with 10 % losses.

**Solar thermal.** η = 0.791 − 4.47·Δθ/G − 0.0069·Δθ²/G (SPF C1734) at 45 °C collector temperature.

**COP.** 0.45 of the Carnot COP between outdoor and supply temperature, at most 7, 0 below −20 °C.

### Deviations from tsib

- C_m from the values of table 12 (medium: 165 kJ/m²K); tsib took the middle of the class bounds (175 kJ/m²K).
- φ_m takes A_m/A_t for the solar gains and φ_st H_tr,w (W/K) for the internal gains, as in annex C; tsib took
  A_f/A_t and the window's U-value per m².
- The air node gets its own gain φ_ia, which esmkit's thermal model takes as its air gain (`ThermalGains.air_kw`).
- Each surface gets the irradiance on its own plane; tsib averaged four facade orientations and two roof planes.
- Walls radiate to the sky with F_r 0.5; tsib used 1.
- The transmission elements are fitted to H_T by the series factor (legacy's `fit_zone`); tsib had no target.
- The SAPM spectral correction takes the absolute airmass; tsib passed the relative one. The inverter comes from
  pvlib's bundled CEC library, the 2018 entry of tsib's 2014 inverter. The yield is not rounded.
- One albedo, 0.2, for the envelope and the PV; tsib's envelope used 0.18.

## Development

```bash
uv sync
uv run ruff check && uv run ruff format --check && uv run mypy src && uv run pytest
```

The tests check against independent references: hand-computed values of the norm equations, the steady state of the
5R1C network by nodal analysis, pvlib called directly, the Carnot formula, and a plausible annual PV yield for
Reichshof (`tests/data/`). `tests/test_architecture.py` keeps out every other tool and confines pvlib to
`buildingkit/solar.py`; `tests/test_naming.py` checks the unit suffixes.

## Licence

MIT, see `LICENSE`. The physics follows tsib (FZJ IEK-3).
