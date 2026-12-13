#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .build/qr
if [[ "$(uname)" == "Darwin" ]]; then
  OPENCL=(-framework OpenCL)
else
  OPENCL=(-lOpenCL)
  CUDA_PREFIX="${CUDA_HOME:-/usr/local/cuda}"
  if [[ -d "$CUDA_PREFIX/include" ]]; then
    OPENCL=(-I"$CUDA_PREFIX/include" -L"$CUDA_PREFIX/lib64" -lOpenCL)
  fi
fi
g++ -O2 -std=c++17 -pthread -ffp-contract=off \
  -I cpp \
  cpp/test/opencl_correctness_qr.cpp "${OPENCL[@]}" -o .build/qr/opencl_correctness_qr
.build/qr/opencl_correctness_qr
