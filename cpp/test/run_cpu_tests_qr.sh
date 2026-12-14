#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .build/qr
g++ -O3 -std=c++17 -pthread -ffp-contract=off \
  -I cpp \
  cpp/test/cpu_correctness_qr.cpp -o .build/qr/cpu_correctness_qr
.build/qr/cpu_correctness_qr