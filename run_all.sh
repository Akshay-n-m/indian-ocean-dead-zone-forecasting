#!/usr/bin/env bash
# =============================================================================
#  run_all.sh - run the whole Oceanic Dead Zone Predictor pipeline end to end
#
#  bash run_all.sh                       full run on real Copernicus data
#  SYNTHETIC=1 QUICK=1 bash run_all.sh   10-15 min smoke test on fake data
#  ONLY="model figures" bash run_all.sh  run selected steps only
#  REGION=east bash run_all.sh           Bay of Bengal instead of the Arabian Sea
#
#  Steps: data bigdata omp cuda model figures
#  West (default): data ~/dzp_data,      results in results/
#  East:           data ~/dzp_data_east, results in results_east/
#  (east skips the omp/cuda hardware benchmarks by default: they don't depend on the region)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)

if [[ -z "${VIRTUAL_ENV:-}" && -f "$HOME/.venvs/dzp/bin/activate" ]]; then
    source "$HOME/.venvs/dzp/bin/activate"
fi
export PATH="/usr/local/cuda/bin:$PATH"
export DZP_QUICK="${QUICK:-0}"
export DZP_REGION="${REGION:-west}"
if [[ "$DZP_REGION" == "west" ]]; then
    SUFFIX=""; DEFAULT_STEPS="data bigdata omp cuda model figures"
else
    SUFFIX="_$DZP_REGION"; DEFAULT_STEPS="data bigdata model figures"
fi
export DZP_DATA="${DZP_DATA:-$HOME/dzp_data$SUFFIX}"   # Linux filesystem = much faster than /mnt/r
RES="results$SUFFIX"
STEPS="${ONLY:-$DEFAULT_STEPS}"
NPROC=$(nproc)
PROC="$DZP_DATA/processed"
mkdir -p "$RES/logs" "$RES/figures"
echo "Region: $DZP_REGION | data: $DZP_DATA | results: $RES/ | steps: $STEPS"

if [[ "$DZP_QUICK" == "1" ]]; then
    THREADS="1,4,$NPROC"; OMP_DAYS=60; BIG="512 512"; BIG_DAYS=5; CUDA_FLAGS="--quick"
else
    THREADS=$(python3 -c "n=$NPROC; print(','.join(str(t) for t in [1,2,4,8,12,16,20,24,32] if t<=n))")
    OMP_DAYS=365; BIG="1024 1024"; BIG_DAYS=20; CUDA_FLAGS=""
fi

step() { echo; echo "==================== $1 ===================="; }
want() { [[ " $STEPS " == *" $1 "* ]]; }
log() { tee "$RES/logs/$1.log"; }
t_all=$(date +%s)

if want data; then
    step "1/6 DATA"
    if [[ "${SYNTHETIC:-0}" == "1" ]]; then
        python data_pipeline/make_synthetic.py 2>&1 | log data
    else
        python data_pipeline/download.py 2>&1 | log data
    fi
fi

if want bigdata; then
    step "2/6 BIG DATA (Dask)"
    python bigdata/build_features.py 2>&1 | log bigdata
    python bigdata/dask_scaling.py 2>&1 | log dask_scaling
fi

if want omp; then
    step "3/6 CPU PARALLEL (C++ / OpenMP)"
    bash cpp/build.sh
    ./cpp/preprocess_omp --input "$PROC/grid_raw.bin" --upsample 6 --days $OMP_DAYS \
        --threads "$THREADS" --label real --out "$RES/omp_real.csv" \
        --csr-out "$PROC/ocean_graph.csr" 2>&1 | log omp_real
    ./cpp/preprocess_omp --synthetic $BIG --upsample 2 --days $BIG_DAYS \
        --threads "$THREADS" --label large_synthetic --out "$RES/omp_large.csv" 2>&1 | log omp_large
    { cat "$RES/omp_real.csv"; tail -n +2 "$RES/omp_large.csv"; } > "$RES/omp_scaling.csv"
fi

if want cuda; then
    step "4/6 GPU PARALLEL (CUDA)"
    bash cuda/build.sh
    ./cuda/spmm_bench --mode all --outdir "$RES" --csr "$PROC/ocean_graph.csr" $CUDA_FLAGS 2>&1 | log cuda
fi

if want model; then
    step "5/6 MACHINE LEARNING (ST-GCN)"
    python model/train.py 2>&1 | log model
fi

if want figures; then
    step "6/6 FIGURES + SUMMARY"
    python viz/make_figures.py 2>&1 | log figures
    python viz/dead_zones.py 2>&1 | log dead_zones
    python viz/satellite_overlay.py 2>&1 | log satellite || echo "(satellite figure skipped - needs internet)"
fi

echo
echo "All done in $(( ($(date +%s) - t_all) / 60 )) min. See $RES/SUMMARY.md and $RES/figures/"
