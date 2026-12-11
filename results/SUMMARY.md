# Results summary

Region: **West coast of India (Arabian Sea)** (8.0–20.0°N, 68.0–77.0°E)

Hardware: GPU NVIDIA GeForce RTX 4060 Laptop GPU

- Worst September for shelf bottom oxygen: **2018** (mean 78.3 mmol m⁻³)
- Peak hypoxic area across years: 33,941 to 98,522 km²; typical peak date Sep
- 7-day ST-GCN, all shelf cells: RMSE 11.6, F1 0.92 (best other: temporal_only, RMSE 12.0, F1 0.93)
- 14-day ST-GCN, all shelf cells: RMSE 16.9, F1 0.88 (best other: temporal_only, RMSE 17.5, F1 0.89)
- 7-day ST-GCN, seasonal cells only: RMSE 12.7, F1 0.92 (best other: temporal_only, RMSE 13.1, F1 0.92)
- 14-day ST-GCN, seasonal cells only: RMSE 18.6, F1 0.88 (best other: temporal_only, RMSE 19.1, F1 0.88)
- Shelf cells: 164 seasonal, 5 permanently hypoxic (oxygen-minimum zone), 73 never hypoxic
- OpenMP best: 5.7x on 20 threads (static schedule, real data)
- SpMM, 4,000,000 nodes, F=4: best GPU kernel cuda_vec4 = 45x vs sequential CPU
- SpMM, 4,000,000 nodes, F=32: best GPU kernel cuda_warp_row = 18x vs sequential CPU
- SpMM, 4,000,000 nodes, F=64: best GPU kernel cuda_crc = 19x vs sequential CPU
- Real upsampled ocean graph (47,340 nodes): cuda_vec4 40x vs sequential
- CUDA streams: 2.56x faster than synchronous transfers
- Regrid: texture 48x vs sequential, global-memory kernel 49x
- Dask: 0.85 GB 4-D oxygen archive, 0.9 s (NetCDF, 1 worker) -> 0.4 s (netcdf + threads, 24 workers, 2.2x)
- ST-GCN training step: CPU 436 ms vs GPU 34 ms per batch (12.8x)

## Separate dead zones
- 9 shelf-edge cells are hypoxic even before the monsoon (oxygen-minimum zone); they are excluded from zone counting. 233 shelf cells remain.
- Hypoxic cells by month (other shelf cells): 1 at the lowest to 67 at the peak; overall peak month Sep (fig16, hypoxia_by_month.csv)
- 2013–2022, June–November: on average 2.0 separate seasonal zones per day (max 6 on 2013-07-04)
- 7-day ST-GCN: zone count exactly right 43% of days (within ±1: 84%), detected 99% of real zones, 3% false zones
- 7-day persistence: zone count exactly right 46% of days (within ±1: 82%), detected 99% of real zones, 1% false zones
- 14-day ST-GCN: zone count exactly right 33% of days (within ±1: 72%), detected 97% of real zones, 4% false zones
- 14-day persistence: zone count exactly right 35% of days (within ±1: 71%), detected 98% of real zones, 2% false zones
- Example dates (fig15):
  - 31 Jul 2021, zone 1: 10,714 km², 8.0-10.0N, off Kollam
  - 31 Jul 2021, zone 2: 3,040 km², 10.8-11.2N, off Kozhikode
  - 31 Jul 2021, zone 3: 2,273 km², 11.8-12.2N, off Kannur
  - 31 Jul 2021, zone 4: 2,254 km², 13.8-14.2N, off Karwar
  - 31 Jul 2021, zone 5: 1,497 km², 14.8-15.0N, off Goa
  - 31 Jul 2021, zone 6: 3,726 km², 15.5-16.2N, off Malvan
  - 20 Jun 2022, zone 1: 1,533 km², 8.0-8.2N, off Thiruvananthapuram
  - 20 Jun 2022, zone 2: 1,530 km², 9.0-9.0N, off Kollam
  - 20 Jun 2022, zone 3: 2,290 km², 9.5-10.0N, off Kochi
  - 20 Jun 2022, zone 4: 1,520 km², 11.0-11.2N, off Kozhikode
  - 20 Jun 2022, zone 5: 2,254 km², 13.8-14.2N, off Karwar
  - 20 Jun 2022, zone 6: 1,497 km², 14.8-15.0N, off Goa
  - 27 Oct 2021, zone 1: 2,288 km², 9.8-10.2N, off Kochi
  - 27 Oct 2021, zone 2: 2,281 km², 10.8-11.2N, off Kozhikode
  - 27 Oct 2021, zone 3: 2,268 km², 12.2-12.8N, off Mangaluru
  - 27 Oct 2021, zone 4: 17,959 km², 13.8-16.8N, off Goa
  - 27 Oct 2021, zone 5: 9,587 km², 17.5-18.2N, off Alibag
