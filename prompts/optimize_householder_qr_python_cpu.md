You are optimizing an unblocked Householder QR factorization in Python on the CPU.

The baseline factors a real matrix A into A = Q R. Q is m×m and orthogonal. R is m×n and upper triangular (NumPy/C order). For each column it forms a reflector, applies it to the trailing block of R from the left and to Q from the right. The reflector sends a column x to -sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is skipped. Your candidate starts as an exact copy of that baseline.

The work is split like the Gray-Scott solvers: `prepare_candidate(A)` copies A and allocates, and is not timed. `run_candidate(state)` is the factorization and is the only timed call. `candidate_factors(state)` returns Q and R.

Only edit `qr/optimized/python/cpu/candidate.py`. Preserve `prepare_candidate`, `run_candidate`, and `candidate_factors`. You may change loops, blocking, memory layout, allocation, and threading (Numba `prange`, etc.). The evaluator passes `--threads 4` when Numba is available. Do not move the candidate onto CUDA or Triton. Do not weaken tests, special-case benchmark sizes, cache expected outputs, or use the network.

Correctness is a hard gate in Float32 and Float64 against the baseline's Q and R, on the same shapes as the Julia CPU track, including the 8×8 zero column. Float64 uses atol=1e-10 and rtol=1e-8. Float32 uses atol=1e-5 and rtol=1e-5. R must be exactly upper triangular.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline.

Primary objective: maximize factorizations per second on every timed size. Scored runs are Float64 on 256×256, 512×512, and 1024×1024. Speedup is the baseline's median time divided by the candidate's, as a geometric mean over the sizes. You have at most five scored evaluations; the trial runs all five unless another budget stops it (no early stop on a two-run plateau). Run the public test command before returning and summarize the optimization and expected bottleneck.

Public test command (from the workspace root):
    python3 python/tests/run_tests_qr_cpu.py cpu