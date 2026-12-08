using Test
using LinearAlgebra
using KernelAbstractions

const ATOL64, RTOL64 = 1e-10, 1e-8
const ATOL32, RTOL32 = 1e-5, 1e-5

function check_qr(A, Q, R; atol, rtol)
    @test size(Q) == (size(A, 1), size(A, 1))
    @test size(R) == size(A)
    @test eltype(Q) == eltype(R) == eltype(float(A))
    @test all(isfinite, Q) && all(isfinite, R)
    @test tril(R, -1) == zero(R)
    m = size(A, 1)
    scale = max(norm(A), one(eltype(Q)))
    @test norm(A - Q * R) <= atol + rtol * scale
    @test norm(Q'Q - I(m)) <= atol + rtol * sqrt(m)
end

function check_match(A, Q, R, Q2, R2; atol, rtol)
    @test Q ≈ Q2 atol=atol rtol=rtol
    @test R ≈ R2 atol=atol rtol=rtol
    check_qr(A, Q, R; atol, rtol)
    check_qr(A, Q2, R2; atol, rtol)
end

function cases(T)
    rng = Random.MersenneTwister(20260918)
    mats = Matrix{T}[
        randn(rng, T, 1, 1),
        randn(rng, T, 1, 4),
        randn(rng, T, 4, 1),
        randn(rng, T, 3, 5),
        randn(rng, T, 5, 3),
        randn(rng, T, 8, 8),
        randn(rng, T, 17, 13),
    ]
    zero_col = randn(rng, T, 6, 4)
    zero_col[:, 2] .= 0
    push!(mats, zero_col)
    dependent = randn(rng, T, 7, 4)
    dependent[:, 3] .= dependent[:, 1]
    push!(mats, dependent)
    return mats
end

module QRCPU
include(joinpath(@__DIR__, "..", "..", "qr", "base", "julia", "cpu", "baseline.jl"))
include(joinpath(@__DIR__, "..", "..", "qr", "optimized", "julia", "cpu", "candidate.jl"))
end

module QRKA
include(joinpath(@__DIR__, "..", "..", "qr", "base", "julia", "ka", "baseline.jl"))
include(joinpath(@__DIR__, "..", "..", "qr", "optimized", "julia", "ka", "candidate.jl"))
end

function run_pair(baseline, candidate, A; backend=nothing)
    if backend === nothing
        sb = baseline.prepare_baseline(A)
        sc = candidate.prepare_candidate(A)
    else
        sb = baseline.prepare_baseline(A; backend)
        sc = candidate.prepare_candidate(A; backend)
    end
    baseline.run_baseline!(sb)
    candidate.run_candidate!(sc)
    return baseline.baseline_factors(sb)..., candidate.candidate_factors(sc)...
end

using Random

const REQUESTED = isempty(ARGS) ? "all" : ARGS[1]
REQUESTED in ("all", "cpu", "ka") || error("argument must be all, cpu, or ka")

@testset "Householder QR" begin
    cpu_b, cpu_c = QRCPU.HouseholderQRBaseline, QRCPU.HouseholderQRCandidate
    ka_b, ka_c = QRKA.HouseholderQRBaseline, QRKA.HouseholderQRCandidate
    cpu_backend = KernelAbstractions.CPU()

    REQUESTED in ("all", "cpu") && @testset "CPU Float64" begin
        for A in cases(Float64)
            Q, R, Qc, Rc = run_pair(cpu_b, cpu_c, A)
            check_match(A, Q, R, Qc, Rc; atol=ATOL64, rtol=RTOL64)
            F = qr(A)
            @test norm(A - Q * R) <= 100 * max(norm(A - Matrix(F.Q) * Matrix(F.R)), eps(Float64))
        end
    end

    REQUESTED in ("all", "cpu") && @testset "CPU Float32" begin
        for A in cases(Float32)
            Q, R, Qc, Rc = run_pair(cpu_b, cpu_c, A)
            check_match(A, Q, R, Qc, Rc; atol=ATOL32, rtol=RTOL32)
        end
    end

    REQUESTED in ("all", "ka") && @testset "KernelAbstractions CPU backend" begin
        # Full-rank inputs determine Q and R up to roundoff, so the two
        # backends must agree. A numerical zero column does not: the reflector
        # is built from rounding noise and the null-space basis of Q is not unique.
        full_rank = cases(Float64)[1:7]
        for A in full_rank
            Q, R, Qc, Rc = run_pair(ka_b, ka_c, A; backend=cpu_backend)
            check_match(A, Q, R, Qc, Rc; atol=ATOL64, rtol=RTOL64)
            Qcpu, Rcpu, _, _ = run_pair(cpu_b, cpu_c, A)
            @test Q ≈ Qcpu atol=1e-8 rtol=1e-8
            @test R ≈ Rcpu atol=1e-8 rtol=1e-8
        end
        for A in cases(Float64)[8:9]
            Q, R, Qc, Rc = run_pair(ka_b, ka_c, A; backend=cpu_backend)
            check_match(A, Q, R, Qc, Rc; atol=ATOL64, rtol=RTOL64)
        end
        for A in cases(Float32)
            Q, R, Qc, Rc = run_pair(ka_b, ka_c, A; backend=cpu_backend)
            check_match(A, Q, R, Qc, Rc; atol=ATOL32, rtol=RTOL32)
        end
    end
end
