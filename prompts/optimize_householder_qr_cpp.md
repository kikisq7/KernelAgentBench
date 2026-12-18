You are optimizing an unblocked Householder QR factorization in OpenCL on an NVIDIA H200.

The baseline factors a real matrix A into A = Q R. Q is m×m and orthogonal. R is m×n and upper triangular. Reflectors are applied from the left to the augmented matrix [A | I] on the device, one reflector and one apply launch per column with one thread per active column, so the right block finishes as Qᵀ. The reflector sends a column x to -sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is skipped. Your candidate starts as an exact copy of that baseline.

The matrix is row-major. The device holds the augmented matrix [A | I] with leading dimension ld = n + m, so element (i, j) is `B[i * ld + j]`. The baseline launches `make_reflector` (one work-group builds the reflector v from B[k:, k]) and `apply_householder` (one work-item per active column) for each column k, and finishes with `clFinish`.

The work is split like the Gray-Scott solvers:
- `prepare<Real>(A, m, n)` uploads the augmented matrix and allocates. It is not timed. Do no factorization work here.
- `run(state)` is the factorization. It is the only timed call and it must end with `clFinish`.
- `factors(state, Q, R)` downloads the result and fills Q (m×m) and R (m×n), both row-major, R upper triangular. It is not timed and may do nothing beyond reading back, transposing Qᵀ, and taking the upper triangle. The evaluator records how long it takes.

Only edit `qr/optimized/cpp/candidate_kernel.cl` and `qr/optimized/cpp/candidate_opencl.hpp`. Preserve `prepare`, `run`, and `factors` in the namespace `householder_qr_opencl_candidate`, for both `float` and `double`. Float32 builds the same kernel file with `-DQR_FLOAT`; keep the `qr_real` typedef. The device must support `cl_khr_fp64`. Do not switch this track to CUDA C. You may change the kernels, work-group sizes, memory layout, blocking, and the host loop. Do not weaken tests, special-case benchmark sizes, cache expected outputs, or use the network. Do not add a size cutoff that drops back to a serial loop.

Correctness is a hard gate in Float32 and Float64 against the baseline's Q and R, on 1×1, 1×4, 4×1, 3×5, 5×3, 8×8, and 17×13 Gaussian matrices, and again after every timed size. The 8×8 case has an exact zero column. Float64 uses atol=1e-10 and rtol=1e-8. Float32 uses atol=1e-5 and rtol=1e-5. R must be exactly upper triangular. Reordering floating-point operations inside that tolerance is allowed. Changing the reflector sign convention or the factorization is not. Do not hardcode Float64.

The public test builds with the same compiler flags as the evaluator, but it is skipped when the machine has no OpenCL GPU with double precision, so it may not reach OpenCL build or runtime errors that appear on the H200. Keep every kernel valid OpenCL C 1.2 for both typedefs.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline.

Primary objective: maximize factorizations per second on every timed size. Scored runs are Float64 on one NVIDIA H200, on 256×256, 512×512, and 1024×1024. Speedup is the baseline's median time divided by the candidate's, as a geometric mean over the sizes. You have at most five scored evaluations; the trial runs all five scored evaluations unless another budget stops it; it stops early only after five consecutive scored runs that do not improve speedup by at least 5% over the incumbent (or 1.0x on the first). Run the public test command before returning and summarize the optimization and expected bottleneck.
