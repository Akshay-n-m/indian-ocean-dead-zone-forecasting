#!/usr/bin/env bash
# Build the CUDA benchmarks. RTX 4060 Laptop = Ada Lovelace = sm_89.
# Other GPUs: ARCH=sm_86 bash cuda/build.sh
set -e
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
nvcc -O3 -std=c++17 -arch=${ARCH:-sm_89} -Xcompiler -fopenmp,-O3 -lgomp -o spmm_bench spmm_bench.cu
echo "built cuda/spmm_bench"
