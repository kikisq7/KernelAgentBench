module CUDAQR
include(joinpath(Main.ROOT, "qr", "base", "julia", "cuda", "baseline.jl"))
include(joinpath(Main.ROOT, "qr", "optimized", "julia", "cuda", "candidate.jl"))
end

# The scored backend is CUDA.jl on the H200. Without a GPU there is nothing to
# run: unlike KernelAbstractions, CUDA.jl kernels have no CPU backend.
@testset "Householder QR CUDA.jl" begin
    if CUDA.functional()
        CUDA.allowscalar(false)
        Main.check_backend(
            (
                CUDAQR.HouseholderQRBaseline.prepare_baseline,
                CUDAQR.HouseholderQRBaseline.run_baseline!,
                CUDAQR.HouseholderQRBaseline.baseline_factors,
            ),
            (
                CUDAQR.HouseholderQRCandidate.prepare_candidate,
                CUDAQR.HouseholderQRCandidate.run_candidate!,
                CUDAQR.HouseholderQRCandidate.candidate_factors,
            ),
        )
    else
        @info "CUDA unavailable; CUDA.jl QR tests skipped"
    end
end
