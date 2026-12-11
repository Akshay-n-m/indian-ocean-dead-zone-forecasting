# Results summary

Region: **East coast of India (Bay of Bengal)** (10.0–22.0°N, 79.0–88.5°E)

- Worst September for shelf bottom oxygen: **2019** (mean 131.3 mmol m⁻³)
- Peak hypoxic area across years: 13,995 to 24,371 km²; typical peak date Aug
- 7-day ST-GCN, all shelf cells: RMSE 11.5, F1 0.92 (best other: temporal_only, RMSE 10.9, F1 0.92)
- 14-day ST-GCN, all shelf cells: RMSE 16.0, F1 0.87 (best other: temporal_only, RMSE 14.9, F1 0.89)
- 7-day ST-GCN, seasonal cells only: RMSE 16.7, F1 0.78 (best other: temporal_only, RMSE 15.7, F1 0.79)
- 14-day ST-GCN, seasonal cells only: RMSE 24.3, F1 0.68 (best other: temporal_only, RMSE 22.0, F1 0.71)
- Shelf cells: 24 seasonal, 8 permanently hypoxic (oxygen-minimum zone), 75 never hypoxic
- Dask: 0.89 GB 4-D oxygen archive, 1.0 s (NetCDF, 1 worker) -> 0.4 s (netcdf + threads, 24 workers, 2.3x)
- ST-GCN training step: CPU 166 ms vs GPU 12 ms per batch (13.3x)

## Separate dead zones
- 18 shelf-edge cells are hypoxic even before the monsoon (oxygen-minimum zone); they are excluded from zone counting. 89 shelf cells remain.
- Hypoxic cells by month (other shelf cells): 0 at the lowest to 3 at the peak; overall peak month Sep (fig16, hypoxia_by_month.csv)
- 2013–2022, June–November: on average 0.2 separate seasonal zones per day (max 3 on 2019-12-25)
- Almost no hypoxia outside the shelf-edge cells: this coast has NO seasonal coastal dead zone at this 0.25° resolution, so there are no zones to forecast and zone scores are not reported.
