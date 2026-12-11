<div align="center">

# Oceanic Dead Zone Prediction along the Indian Coast

**Forecasting coastal hypoxia 7 and 14 days ahead with a hybrid CPU–GPU spatio-temporal graph network**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-sm__89-76B900?logo=nvidia&logoColor=white)
![OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C?logo=cplusplus&logoColor=white)
![Dask](https://img.shields.io/badge/Dask-xarray-FDA061?logo=dask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

*Project 24PP10 · Department of Artificial Intelligence and Data Science · Ramaiah Institute of Technology, Bengaluru*

<img src="results/figures/fig14_satellite_forecast.png" width="85%" alt="14-day dead zone forecast over a MODIS satellite image of the west coast of India">

<sub>Forecast issued 22 Sep 2022 for 6 Oct 2022, drawn over the NASA MODIS Terra image of 5 Oct 2022.</sub>

</div>

---

## Overview

Every summer monsoon, upwelling brings low-oxygen water onto the **west Indian continental shelf**, creating one of the largest seasonal coastal *dead zones* in the world. Here, bottom oxygen drops below 62.5 mmol m⁻³ (≈ 2 mg/L) and fish and shellfish either leave or die.

This project forecasts where and when that happens, **7 and 14 days ahead**, using ten years (2013–2022) of daily satellite-assimilated ocean data. It runs as one end-to-end pipeline that combines four areas:

| Domain | What it does | Code |
|---|---|---|
| **Big data analytics** | Dask/xarray processes a 4-D ocean archive out-of-core: bottom-oxygen extraction, climatology and anomalies, hypoxic-area statistics, lead/lag analysis | [`bigdata/`](bigdata) |
| **CPU parallel programming** | C++17/OpenMP preprocessing: cloud/land masking, mask-aware bilinear regridding, `float4` packing, directed CSR graph construction, with static, dynamic and guided scheduling | [`cpp/`](cpp) |
| **GPU parallel programming** | CUDA: four sparse graph-aggregation (SpMM) kernels including GE-SpMM-style row caching, multi-stream transfer overlap, texture-memory regridding | [`cuda/`](cuda) |
| **Machine learning** | ST-GCN on a directed graph weighted by ocean currents, compared against persistence, climatology, anomaly persistence and a temporal-only ablation | [`model/`](model) |

```
Copernicus NetCDF ──► Dask (big data) ──► C++/OpenMP (CPU) ──► CUDA (GPU) ──► ST-GCN (ML) ──► maps, zones, metrics
```

## Key results

All numbers come from the real-data run on an Intel i7-13700HX and an NVIDIA RTX 4060 Laptop GPU (8 GB). The full set is in [`results/SUMMARY.md`](results/SUMMARY.md).

**Forecast accuracy.** Test period 2021–2022, monsoon season, 242 shelf cells. RMSE in mmol m⁻³ (lower is better).

| Model | 7-day RMSE | 14-day RMSE |
|---|---:|---:|
| Persistence | 14.55 | 22.88 |
| Climatology | 26.31 | 26.31 |
| Anomaly persistence | 12.77 | 18.10 |
| Temporal-only (ablation) | 12.04 | 17.46 |
| **ST-GCN (ours)** | **11.56** | **16.92** |

The ST-GCN reaches a hypoxia-detection F1 score of **0.92** at 7 days and **0.88** at 14 days. Splitting hypoxic cells into separate dead zones, it detects **99 %** of real zones at 7 days with **3 %** false zones.

**Parallel speed-ups.** All speed-ups are measured against sequential CPU code.

| Component | Result |
|---|---|
| OpenMP preprocessing (real data) | **5.75×** on 20 threads (static schedule) |
| CUDA SpMM, 4 M nodes | **44.6×** (`vec4`, F = 4) · **18.9×** (row-caching, F = 64) |
| CUDA SpMM, real ocean graph (47,340 nodes) | **40.5×** |
| CUDA streams (8 streams, breadth-first) | **2.56×** over synchronous transfers |
| Texture-memory regridding | **≈ 48×** |
| ST-GCN training step, GPU vs CPU | **12.8×** (34 ms vs 436 ms per batch) |
| Dask threaded workers | **2.2×** |

<table>
<tr>
<td><img src="results/figures/fig5_forecast_maps.png" alt="Forecast maps"></td>
<td><img src="results/figures/fig15_dead_zone_forecasts.png" alt="Separate dead zone forecasts"></td>
</tr>
<tr>
<td><img src="results/figures/fig9_cuda_spmm.png" alt="CUDA SpMM speed-up"></td>
<td><img src="results/figures/fig7_openmp_scaling.png" alt="OpenMP scaling"></td>
</tr>
</table>

## Data

Copernicus Marine global reanalysis, daily, 2013–2022:

| Dataset | Variables | Resolution |
|---|---|---|
| `GLOBAL_MULTIYEAR_BGC_001_029` | dissolved oxygen (target), chlorophyll-a | 0.25°, 0–230 m |
| `GLOBAL_MULTIYEAR_PHY_001_030` | sea temperature, currents (u, v) | 1/12° |
| NASA GIBS (MODIS Terra, Blue Marble) | true-colour imagery, used for display only | WMS |

| Region | Area | Results folder |
|---|---|---|
| West coast, Arabian Sea (default) | 68–77 °E, 8–20 °N | [`results/`](results) |
| East coast, Bay of Bengal | 79–88.5 °E, 10–22 °N | [`results_east/`](results_east) |

The data is split by year, so the model never sees the test period: **train 2013–2019 · validate 2020 · test 2021–2022**.

## Getting started

**Requirements.** Linux or Windows 11 with WSL2, an NVIDIA GPU with a CUDA toolkit, g++ ≥ 11, Python ≥ 3.10, and a free [Copernicus Marine](https://data.marine.copernicus.eu) account.

```bash
git clone https://github.com/Akshay-n-m/indian-ocean-dead-zone-forecasting.git
cd indian-ocean-dead-zone-forecasting
bash scripts/setup_wsl.sh            # compilers, CUDA toolkit, Python venv (one time, ~20 min)
source ~/.venvs/dzp/bin/activate
copernicusmarine login
```

**Run.**

```bash
SYNTHETIC=1 QUICK=1 bash run_all.sh    # smoke test on synthetic data (~10 min)
bash run_all.sh                        # full run, west coast (~1–2 h, mostly download)
REGION=east bash run_all.sh            # east coast (Bay of Bengal)
ONLY="model figures" bash run_all.sh   # selected steps: data bigdata omp cuda model figures
```

About 2 GB of data is downloaded to `~/dzp_data`. Outputs go to `results/`: figures at 300 DPI, a CSV for every table, and `SUMMARY.md`.

<details>
<summary>Troubleshooting</summary>

- **`nvcc: command not found`**: run `export PATH=/usr/local/cuda/bin:$PATH`.
- **Wrong GPU architecture**: run `ARCH=sm_86 bash cuda/build.sh` with the value for your GPU.
- **A download fails for a year**: check the dataset IDs in `dzp/config.py`. The newest years come from the `myint` datasets.
- **Out of GPU memory during training**: run `python model/train.py --batch 16`.

</details>

## Repository structure

```
├── dzp/               configuration (regions, years, thresholds), graph builder, metrics
├── data_pipeline/     Copernicus download, synthetic test data
├── bigdata/           Dask feature pipeline and scaling benchmark
├── cpp/               OpenMP preprocessing (mask, regrid, pack, CSR), verified against sequential code
├── cuda/              SpMM kernels, CUDA streams, texture regridding, verified against the CPU
├── model/             ST-GCN network, training, baselines and evaluation
├── viz/               figures, dead-zone tracking, satellite overlay
├── results/           west coast results: figures, CSV tables, summary
├── results_east/      east coast results
├── report/            project report (PDF)
├── scripts/           environment setup
└── run_all.sh         end-to-end pipeline
```

## Limitations

- The oxygen data is model reanalysis that assimilates satellite and float observations. It is not a direct measurement.
- At 0.25° resolution the Bay of Bengal shows no distinct seasonal shelf dead zone, and there the ST-GCN does not beat the temporal-only model.
- The clouds in the OpenMP masking stage are simulated, because reanalysis data has no cloud gaps.
- Wind, salinity and ISRO/INCOIS products are not used yet. The pipeline is built so they can be added as extra node features.

## Team

| Name | USN |
|---|---|
| Akshay N M | 1MS25AD400 |
| Aditya Bizli | 1MS24AD004 |
| Adhoksh H S | 1MS24AD003 |
| Srajan | 1MS24AD058 |

**Guide:** Dr. Vinay T R, Department of AI & DS, Ramaiah Institute of Technology.

## Acknowledgements

This study used E.U. Copernicus Marine Service information, and imagery from NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information System (ESDIS).

## License

Released under the [MIT License](LICENSE).
