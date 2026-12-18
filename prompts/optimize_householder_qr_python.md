You are optimizing an unblocked Householder QR factorization in Python with Triton on an NVIDIA H200.

The baseline factors a real matrix A into A = Q R. Q is m×m and orthogonal. R is m×n and upper triangular. Reflectors are applied from the left to the augmented matrix [A | I] on the device, one reflector and one apply launch per column with one thread per active column, so the right block finishes as Qᵀ. The reflector sends a column x to -sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is skipped. Your candidate starts as an exact copy of that baseline.

B is a torch tensor of shape (m, n + m), row-major, so element (i, j) is `B[i * ld + j]` with ld = n + m. The baseline builds each reflector with torch operations on the device (no host read-back: the zero-column test is a `torch.where`) and launches the Triton kernel `apply_householder` once per column.

The work is split like the Gray-Scott solvers:
- `prepare_candidate(A)` takes a NumPy matrix, uploads the augmented matrix to the GPU, and allocates. It is not timed. Do no factorization work here.
- `run_candidate(state)` is the factorization. It is the only timed call, and it must finish its device work before it returns.
- `candidate_factors(state)` returns Q and R as NumPy arrays. It is not timed. It may copy device data to the host and transpose or take the upper triangle, as the baseline does, and nothing else. The evaluator records how long it takes.

Only edit `qr/optimized/python/gpu/candidate.py`. Preserve `prepare_candidate`, `run_candidate`, and `candidate_factors`. You may change the Triton kernels, block sizes, `num_warps`, memory layout, blocking, and the host loop inside that file. Keep the candidate on Triton and torch. Do not weaken tests, special-case benchmark sizes, cache expected outputs, or use the network. Do not add a size cutoff that drops back to a serial loop.

Correctness is a hard gate in Float32 and Float64 against the baseline's Q and R, on 1×1, 1×4, 4×1, 3×5, 5×3, 8×8, and 17×13 Gaussian matrices, and again after every timed size. The 8×8 case has an exact zero column. Float64 uses atol=1e-10 and rtol=1e-8. Float32 uses atol=1e-5 and rtol=1e-5. R must be exactly upper triangular. Reordering floating-point operations inside that tolerance is allowed. Changing the reflector sign convention or the factorization is not. Do not hardcode Float64.

The dtype follows the input: Float32 and Float64 matrices both occur, so do not assume one. The public test needs torch, Triton, and a CUDA GPU, and is skipped on a machine without them, so it cannot catch a Triton compile error before your scored evaluation. Compile errors come back to you as an error result with the stack.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline.

Primary objective: maximize factorizations per second on every timed size. Scored runs are Float64 on one NVIDIA H200, on 256×256, 512×512, and 1024×1024. Speedup is the baseline's median time divided by the candidate's, as a geometric mean over the sizes. You have at most five scored evaluations; the trial runs all five scored evaluations unless another budget stops it; it stops early only after five consecutive scored runs that do not improve speedup by at least 5% over the incumbent (or 1.0x on the first). Run the public test command before returning and summarize the optimization and expected bottleneck.
