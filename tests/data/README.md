# Test data

`reichshof_weather_2025.csv`: hourly weather of 2025 at 50.9315° N, 7.7143° E (Reichshof), ERA5 reanalysis
retrieved from the Open-Meteo historical weather API (`temperature_2m`, `shortwave_radiation`,
`diffuse_radiation`, `direct_normal_irradiance`, `wind_speed_10m`), licensed CC BY 4.0
(Open-Meteo, Copernicus Climate Change Service). Open-Meteo gives radiation as the mean of the preceding hour,
so each row is stamped at the middle of its hour, in UTC. Temperature and wind are instantaneous values and
carry the same stamp.
