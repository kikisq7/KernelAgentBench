You are optimizing an unblocked Householder QR factorization in C++ on the CPU.

The baseline factors a real matrix A into A = Q R. Q is m×m and orthogonal. R is m×n and upper triangular, stored row-major. For each column it forms a reflector, applies it to the trailing block of R from the left and to Q from the right. The reflector sends a column x to -sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is skipped. Your candidate starts as an exact copy of that baseline.

The work is split like the Gray-Scott solvers: `prepare` copies A and allocates; `run` is the timed factorization; `factors` returns Q and R. Only `run` is timed.

Only edit `qr/optimized/cpp/cpu/candidate.hpp`. Preserve the `householder_qr_cpu_candidate` API: `prepare`, `run`, and `factors` for both `float` and `double`. You may change loops, blocking, memory layout, allocation, and threading (`threads_for` from `qr/base/cpp/cpu/threads.hpp`). The evaluator sets `cpu_thread_count()` from `--threads` (4). Do not weaken tests, special-case benchmark sizes, cache expected outputs, or use the network. Do not add a size cutoff that drops back to a serial loop.

Correctness is a hard gate in Float32 and Float64 against the baseline's Q and R, on 1×1, 1×4, 4×1, 3×5, 5×3, 8×8, and 17×13 Gaussian matrices, and again after every timed size. The 8×8 case has an exact zero column. Float64 uses atol=1e-10 and rtol=1e-8. Float32 uses atol=1e-5 and rtol=1e-5. R must be exactly upper triangular.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline.

Primary objective: maximize factorizations per second on every timed size. Scored runs are Float64 on 256×256, 512×512, and 1024×1024. Speedup is the baseline's median time divided by the candidate's, as a geometric mean over the sizes. You have at most five scored evaluations; the trial runs all five unless another budget stops it (no early stop on a two-run plateau). Run the public test command before returning and summarize the optimization and expected bottleneck.

Public test command (from the workspace root):
    bash cpp/test/run_cpu_tests_qr.sh