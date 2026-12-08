#!/bin/sh
# Correctness for the CPU Householder baseline and the same algorithm on the
# KernelAbstractions CPU backend. GPU timing is a separate evaluate_qr.jl run
# with --backend ka --device cuda.
set -eu
cd "$(dirname "$0")/../.."
julia --threads=4 --project=julia julia/test/runtests_qr.jl
