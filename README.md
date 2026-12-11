# Oceanic Dead Zone Predictor

Forecasting coastal hypoxia (dead zones) on the **west Indian continental shelf** 7 and 14 days ahead. The project combines three domains in one pipeline:

| Domain | What it does | Code |
|---|---|---|
| **Big data analytics** | Dask processes ~10 years of daily 4-D ocean data out-of-core: bottom-oxygen extraction, regridding, climatology and anomalies, hypoxic-area statistics, lead/lag analysis | `bigdata/` |
| **CPU parallel programming** | C++/OpenMP preprocessing: cloud/land masking, bilinear regridding, float4 packing, directed CSR graph construction; compares static, dynamic and guided scheduling | `cpp/` |
| **GPU parallel programming** | CUDA: four sparse graph-aggregation (SpMM) kernels including GE-SpMM-style row caching, CUDA streams overlapping PCIe transfers, and texture-memory regridding | `cuda/` |
| **Machine learning** | ST-GCN on a directed, current-weighted ocean graph vs. persistence, climatology, anomaly-persistence and a temporal-only ablation | `model/` |

```
Copernicus NetCDF ──► Dask (big data) ──► C++/OpenMP (CPU) ──► CUDA (GPU) ──► ST-GCN (ML) ──► maps + charts
```

## Data

Copernicus Marine global reanalysis, 68–77°E × 8–20°N, 2013–2022:
- `GLOBAL_MULTIYEAR_BGC_001_029`: dissolved oxygen (target) and chlorophyll-a, 0.25°, 0–230 m
- `GLOBAL_MULTIYEAR_PHY_001_030`: SST and surface currents (u, v), 1/12°

The split is by year, so the model never sees the test period: train 2013–2019, validate 2020, test 2021–2022. Hypoxia means bottom O₂ < 62.5 mmol m⁻³ (≈ 2 mg/L). Graph nodes are shelf cells shallower than 200 m.

**Limitations to state in the report:** the oxygen is model reanalysis, not direct observation. Wind, salinity and ISRO/INCOIS products are not used in this prototype, and the pipeline is built so they can be added. The clouds in the OpenMP stage are simulated, because reanalysis data has no cloud gaps.

## Setup (Windows 11 + WSL2), one time

1. **Update the Windows NVIDIA driver** (GeForce Experience or nvidia.com). Do *not* install a driver inside WSL.
2. **Install WSL2 + Ubuntu.** In PowerShell as administrator, run `wsl --install -d Ubuntu-24.04`, reboot, then create your Linux user.
3. **Open Ubuntu** and go to the project:
   ```bash
   cd /mnt/r/Dead_zone_predictor
   # if /mnt/r doesn't exist:  sudo mkdir -p /mnt/r && sudo mount -t drvfs R: /mnt/r
   bash scripts/setup_wsl.sh            # ~15-20 min: compilers, CUDA toolkit, Python packages
   source ~/.venvs/dzp/bin/activate
   ```
4. **Create a free Copernicus Marine account** at https://data.marine.copernicus.eu, then run `copernicusmarine login`.

Disk use: about 2 GB of data (stored in `~/dzp_data` inside WSL for speed), plus about 8 GB for the CUDA toolkit and PyTorch.

## Run

```bash
SYNTHETIC=1 QUICK=1 bash run_all.sh    # 1) smoke test on fake data (~10-15 min) - checks everything works
bash run_all.sh                        # 2) real run: download + all stages (~1-2 h, mostly download)
ONLY="model figures" bash run_all.sh   # re-run selected steps: data bigdata omp cuda model figures
REGION=east bash run_all.sh            # east coast (Bay of Bengal): own data + results_east/ folder
```

**Two regions.** `REGION=west` (default): Arabian Sea, 68–77°E × 8–20°N. `REGION=east`: Bay of Bengal, 79–88.5°E × 10–22°N (box chosen to leave out Sri Lanka and Bangladesh). Each region keeps its own data folder (`~/dzp_data`, `~/dzp_data_east`) and results folder (`results/`, `results_east/`). The east run skips the OpenMP/CUDA benchmarks, because they don't depend on the region.

**Separate dead zones.** `viz/dead_zones.py` splits hypoxic shelf cells into connected patches (8-neighbour, at least 2 cells), names each by its nearest coastal town, and checks whether the forecast predicted the right number and positions of zones (fig15, fig16, `dead_zone_skill.csv`).

Results:
- `results/SUMMARY.md`: headline numbers
- `results/figures/`: 13 figures at 300 DPI (maps, forecast skill, scaling and speedup charts)
- `results/*.csv`: raw numbers for every table
- `results/logs/`: full console output of each step

Synthetic-data figures are stamped **SYNTHETIC TEST DATA**. Never report those numbers.

## Project layout

```
dzp/            config (region, years, thresholds), graph builder, metrics
data_pipeline/  download.py (Copernicus), make_synthetic.py (test data)
bigdata/        build_features.py (Dask analytics + exports), dask_scaling.py
cpp/            build.sh + preprocess_omp.cpp: OpenMP masking/regrid/pack/CSR, verified vs sequential
cuda/           build.sh + spmm_bench.cu: SpMM kernels, streams, texture regrid, verified vs CPU
model/          stgcn.py (network), train.py (training, baselines, evaluation)
viz/            make_figures.py: all figures + SUMMARY.md
```

## Push to GitHub

```bash
sudo apt install gh && gh auth login
git init && git add . && git commit -m "Oceanic dead zone predictor"
gh repo create dead-zone-predictor --private --source=. --push
```

## Troubleshooting

- **`nvcc: command not found`**: run `export PATH=/usr/local/cuda/bin:$PATH`.
- **CUDA compile error about the architecture**: run `ARCH=sm_86 bash cuda/build.sh` (or the value for your GPU).
- **A download fails for a year**: check the dataset IDs in `dzp/config.py` on the Copernicus website. The newest years come from the "myint" datasets.
- **Out of GPU memory in training**: run `python model/train.py --batch 16`.
- **Anything else**: send the relevant `results/logs/<step>.log` to Claude.
