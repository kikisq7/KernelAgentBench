You are optimizing an unblocked Householder QR factorization in Julia with CUDA.jl on an NVIDIA H200.

The baseline factors a real matrix A into A = Q R. Q is m×m and orthogonal. R is m×n and upper triangular. Reflectors are applied from the left to the augmented matrix [A | I] on the device, one reflector and one apply launch per column with one thread per active column, so the right block finishes as Qᵀ. The reflector sends a column x to -sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is skipped. Your candidate starts as an exact copy of that baseline. The baseline is the supplied KernelAbstractions routine with its `@kernel` written as a `@cuda` kernel.

The work is split like the Gray-Scott solvers:
- `prepare_candidate(A)` copies A to the device as the augmented matrix and allocates. It is not timed. Do no factorization work here.
- `run_candidate!(state)` is the factorization. It is the only timed call, and it must finish its device work before it returns.
- `candidate_factors(state)` returns Q and R. It is not timed. It may copy device data to the host and transpose or take the upper triangle, as the baseline does, and nothing else. The evaluator records how long it takes.

Only edit `qr/optimized/julia/cuda/candidate.jl`. Preserve `prepare_candidate`, `run_candidate!`, and `candidate_factors`. You may change the `@cuda` kernels, launch parameters, block size, memory layout, blocking, and the host loop inside that file. Do not weaken tests, special-case benchmark sizes, cache expected outputs, or use the network. Do not add a size cutoff that drops back to a serial loop.

Correctness is a hard gate in Float32 and Float64 against the baseline's Q and R, on 1×1, 1×4, 4×1, 3×5, 5×3, 8×8, and 17×13 Gaussian matrices, and again after every timed size. The 8×8 case has an exact zero column. Float64 uses atol=1e-10 and rtol=1e-8. Float32 uses atol=1e-5 and rtol=1e-5. R must be exactly upper triangular. Reordering floating-point operations inside that tolerance is allowed. Changing the reflector sign convention or the factorization is not. Do not hardcode Float64.

Keep the candidate on CUDA.jl: do not switch to KernelAbstractions. On the H200, indexing a single element of a device array from host code (`v[1]`, `B[i, j]`) is an error, not a slow path. The public test needs a GPU and is skipped on a machine without one, so it cannot catch that or any other CUDA-only error before your scored evaluation. Use broadcasts, views, reductions, and kernels on device arrays.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline.

Primary objective: maximize factorizations per second on every timed size. Scored runs are Float64 on one NVIDIA H200, on 256×256, 512×512, and 1024×1024. Speedup is the baseline's median time divided by the candidate's, as a geometric mean over the sizes. You have at most five scored evaluations; the trial runs all five scored evaluations unless another budget stops it; it stops early only after five consecutive scored runs that do not improve speedup by at least 5% over the incumbent (or 1.0x on the first). Run the public test command before returning and summarize the optimization and expected bottleneck.
