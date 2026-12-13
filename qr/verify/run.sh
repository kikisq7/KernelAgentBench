#!/bin/sh
# Correctness checks for the Householder QR baselines and candidates, like
# stencil3d/verify/run.sh. The KernelAbstractions test also runs on CUDA when
# this machine has a working GPU. The CUDA.jl, OpenCL, and Triton tests skip
# without the matching device.
set -eu
cd "$(dirname "$0")/../.."
julia --threads=4 --project=julia julia/test/runtests_qr.jl cpu
julia --threads=4 --project=julia julia/test/runtests_qr.jl ka
julia --project=julia julia/test/runtests_qr.jl cuda
bash cpp/test/run_opencl_tests_qr.sh
python3 python/tests/run_tests_qr.py triton
