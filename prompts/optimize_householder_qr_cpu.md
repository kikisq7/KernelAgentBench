You are optimizing an unblocked Householder QR factorization in Julia on the CPU.

The baseline factors a real matrix A into A = Q R. Q is m×m and orthogonal. R is m×n and upper triangular. The reflector is the stable choice that sends a column x to -sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is left unchanged. Your candidate starts as an exact copy of that baseline.

Only edit `qr/optimized/julia/cpu/candidate.jl`. Preserve `prepare_candidate`, `run_candidate!`, and `candidate_factors`. You may change loops, blocking, memory layout, allocation, and threading inside that file. Do not weaken tests, special-case benchmark dimensions, cache expected outputs, or introduce network access.

Caveats:
- Keep the factorization. From the same A, the candidate's Q and R must satisfy A ≈ Q R, QᵀQ ≈ I, and R upper triangular, and they must match the baseline within atol=1e-10 and rtol=1e-8 in Float64. Float32 is also checked, at atol=rtol=1e-5. Reordering floating-point operations is fine at that tolerance. Changing the factorization is not.
- A numerically dependent column does not have a unique null-space basis. Do not force a sign convention that the baseline does not use. On the 17×13 repeated-column case the scorer does not compare your Q and R to the baseline's; it only requires A ≈ Q R, QᵀQ ≈ I, and exactly upper-triangular R. Every other case, and every timed size, is also compared to the baseline factors.
- Do not add a size cutoff that skips the parallel factorization and falls back to a serial loop.
- The scored path is the CPU. Do not move the candidate onto CUDA.jl or KernelAbstractions.
- Use Julia threads: `Threads.@threads`, `Threads.@spawn`, or Polyester.jl `@batch`. Call them iteratively, not recursively. The evaluator starts Julia with 4 threads.

Correctness shapes are 1×1, 1×4, 4×1, 3×5, 5×3, 8×8, and 17×13, in Float32 and Float64. The 8×8 case has an exact zero column. The 17×13 case has a repeated column. Timed runs are Float64 on 256×256, 512×512, and 1024×1024. One call is one factorization. Speedup is the baseline median divided by the candidate median, as a geometric mean over those three sizes.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline, so the first evaluation should be about 1.0x.

Primary objective: maximize factorizations per second on every timed size. You have at most five scored evaluations. The trial stops after two consecutive scored runs that do not improve speedup by at least 5% over the incumbent (or 1.0x on the first). Run the public test command before returning and summarize the optimization and expected bottleneck.
