You are optimizing an unblocked Householder QR factorization in Julia with KernelAbstractions. The scored device is one NVIDIA H200 (`CUDABackend`). The same kernels must also run on `CPU()`, which is what the public test uses.

The baseline factors a real matrix A into A = Q R. Q is m×m and orthogonal. R is m×n and upper triangular. Reflectors are applied from the left to the augmented matrix [A | I], so the right block finishes as Qᵀ and is transposed on return. The reflector sends a column x to -sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is left unchanged. Your candidate starts as an exact copy of that baseline.

Only edit `qr/optimized/julia/ka/candidate.jl`. Preserve `prepare_candidate`, `run_candidate!`, and `candidate_factors`. You may change the `@kernel`s, launch parameters, workgroup size, memory layout, and the host loop inside that file. Do not weaken tests, special-case benchmark dimensions, cache expected outputs, or introduce network access.

Caveats:
- Keep the factorization. From the same A, the candidate's Q and R must satisfy A ≈ Q R, QᵀQ ≈ I, and R upper triangular, and they must match the baseline within atol=1e-10 and rtol=1e-8 in Float64. Float32 is also checked, at atol=rtol=1e-5. Reordering floating-point operations is fine at that tolerance. Changing the factorization is not.
- Stay in KernelAbstractions. Do not rewrite the scored path as CUDA.jl `@cuda`, and do not use CUDA-only intrinsics. `@index` must be the entire right-hand side of an assignment. The reflector vector must be an owning copy before a launch writes the column it came from, and a device scalar must be copied to the host before it is used as a Julia branch condition.
- Do not add a size cutoff that skips the kernel and falls back to a serial loop.
- A numerically dependent column does not have a unique null-space basis. Do not force a sign convention that the baseline does not use. On the 17×13 repeated-column case the scorer does not compare your Q and R to the baseline's; it only requires A ≈ Q R, QᵀQ ≈ I, and exactly upper-triangular R. Every other case, and every timed size, is also compared to the baseline factors.

Correctness shapes are 1×1, 1×4, 4×1, 3×5, 5×3, 8×8, and 17×13, in Float32 and Float64. The 8×8 case has an exact zero column. The 17×13 case has a repeated column. Timed runs are Float64 on one NVIDIA H200, on 256×256, 512×512, and 1024×1024. One call is one factorization. Timing uses CUDA events. Speedup is the baseline median divided by the candidate median, as a geometric mean over those three sizes.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline, so the first evaluation should be about 1.0x.

Primary objective: maximize factorizations per second on every timed size. You have at most five scored evaluations. The trial stops after two consecutive scored runs that do not improve speedup by at least 5% over the incumbent (or 1.0x on the first). Run the public test command before returning and summarize the optimization and expected bottleneck.

On a laptop without a GPU, the public test runs the KernelAbstractions CPU backend. That is not the scored timing. The H200 evaluator is the gate.
