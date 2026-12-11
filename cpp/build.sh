#!/usr/bin/env bash
# Build the OpenMP preprocessing program.
set -e
cd "$(dirname "$0")"
${CXX:-g++} -O3 -march=native -std=c++17 -fopenmp -Wall -o preprocess_omp preprocess_omp.cpp
echo "built cpp/preprocess_omp"
