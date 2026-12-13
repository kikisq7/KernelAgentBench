module KAQR
include(joinpath(Main.ROOT, "qr", "base", "julia", "ka", "baseline.jl"))
include(joinpath(Main.ROOT, "qr", "optimized", "julia", "ka", "candidate.jl"))
end

const KAQR_BASELINE = (
    KAQR.HouseholderQRBaseline.prepare_baseline,
    KAQR.HouseholderQRBaseline.run_baseline!,
    KAQR.HouseholderQRBaseline.baseline_factors,
)
const KAQR_CANDIDATE = (
    KAQR.HouseholderQRCandidate.prepare_candidate,
    KAQR.HouseholderQRCandidate.run_candidate!,
    KAQR.HouseholderQRCandidate.candidate_factors,
)

# The scored backend is CUDA. Without a GPU the same kernels run on
# KernelAbstractions' CPU backend. That runs the launch and the host loop, but
# it cannot catch CUDA-only errors such as scalar indexing of a device array.
@testset "Householder QR KernelAbstractions CPU" begin
    Main.check_backend(KAQR_BASELINE, KAQR_CANDIDATE; prepare_kwargs=(backend=KernelAbstractions.CPU(),))
end

if CUDA.functional()
    CUDA.allowscalar(false)
    @testset "Householder QR KernelAbstractions CUDA" begin
        Main.check_backend(KAQR_BASELINE, KAQR_CANDIDATE; prepare_kwargs=(backend=CUDABackend(),))
    end
end
