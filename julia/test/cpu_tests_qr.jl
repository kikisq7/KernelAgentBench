module CPUQR
include(joinpath(Main.ROOT, "qr", "base", "julia", "cpu", "baseline.jl"))
include(joinpath(Main.ROOT, "qr", "optimized", "julia", "cpu", "candidate.jl"))
end

const CPUQR_BASELINE = (
    CPUQR.HouseholderQRBaseline.prepare_baseline,
    CPUQR.HouseholderQRBaseline.run_baseline!,
    CPUQR.HouseholderQRBaseline.baseline_factors,
)
const CPUQR_CANDIDATE = (
    CPUQR.HouseholderQRCandidate.prepare_candidate,
    CPUQR.HouseholderQRCandidate.run_candidate!,
    CPUQR.HouseholderQRCandidate.candidate_factors,
)

@testset "Householder QR CPU" begin
    Main.check_backend(CPUQR_BASELINE, CPUQR_CANDIDATE)
end
