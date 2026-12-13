using Test
using LinearAlgebra
using Random
using KernelAbstractions
using CUDA

# Public correctness test for Householder QR, laid out like runtests_3d.jl.
# The candidate must match its baseline in Float64 and Float32 on the scored
# correctness shapes. The baselines are also checked against LinearAlgebra.

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const REQUESTED = isempty(ARGS) ? "cpu" : ARGS[1]
REQUESTED in ("cpu", "ka", "cuda") || error("backend must be cpu, ka, or cuda")

const SHAPES = ((1, 1), (1, 4), (4, 1), (3, 5), (5, 3), (8, 8), (17, 13))
const EXTRA_SHAPES = ((6, 4), (33, 20), (20, 33), (64, 64))
const ATOL, RTOL = 1e-10, 1e-8

tolerances(T) = T == Float32 ? (1e-5, 1e-5) : (ATOL, RTOL)

# Same matrices as julia/evaluate_qr.jl: Gaussian, identical values in both
# dtypes, an exact zero column in 8x8.
function test_matrix(shape, ::Type{T}) where {T}
    m, n = shape
    A = randn(MersenneTwister(20260918 + 1000m + n), Float64, m, n)
    (m, n) == (8, 8) && (A[:, 2] .= 0)
    return T.(A)
end

function factor(prepare, run!, factors, A; kwargs...)
    state = prepare(copy(A); kwargs...)
    run!(state)
    Q, R = factors(state)
    return Array(Q), Array(R)
end

function check_factors(A, Q, R, Qb, Rb)
    T = eltype(A)
    atol, rtol = tolerances(T)
    m, n = size(A)
    @test eltype(Q) == T && eltype(R) == T
    @test size(Q) == (m, m) && size(R) == (m, n)
    @test all(isfinite, Q) && all(isfinite, R)
    @test all(iszero, tril(R, -1))
    @test Q ≈ Qb atol=atol rtol=rtol
    @test R ≈ Rb atol=atol rtol=rtol
end

# The baseline itself: a QR factorization, with LAPACK's R up to row signs.
function check_is_qr(A, Q, R)
    T = eltype(A)
    atol, rtol = tolerances(T)
    m = size(A, 1)
    @test norm(A - Q * R) <= atol + rtol * max(norm(A), 1)
    @test norm(Q'Q - I(m)) <= atol + rtol * sqrt(m)
    F = qr(Float64.(A))
    R_lapack = zeros(m, size(A, 2))
    R_lapack[1:size(F.R, 1), :] = F.R
    @test abs.(R) ≈ abs.(R_lapack) atol=10atol rtol=10rtol
end

function check_backend(baseline, candidate; prepare_kwargs=NamedTuple())
    for T in (Float64, Float32)
        for shape in (SHAPES..., EXTRA_SHAPES...)
            A = test_matrix(shape, T)
            Qb, Rb = factor(baseline..., A; prepare_kwargs...)
            Q, R = factor(candidate..., A; prepare_kwargs...)
            check_is_qr(A, Qb, Rb)
            check_factors(A, Q, R, Qb, Rb)
        end
        # A zero column is skipped, so R keeps an exact zero there.
        A = test_matrix((8, 8), T)
        Qb, Rb = factor(baseline..., A; prepare_kwargs...)
        @test all(iszero, Rb[:, 2])
    end
end

REQUESTED == "cpu" && include("cpu_tests_qr.jl")
REQUESTED == "ka" && include("ka_tests_qr.jl")
REQUESTED == "cuda" && include("cuda_tests_qr.jl")
