module HouseholderQRBaseline

# GPU Householder QR on CUDA.jl. It is the supplied KernelAbstractions
# routine (qr/base/julia/ka/baseline.jl) with the `@kernel` replaced by a
# `@cuda` kernel and nothing else changed: one reflector per column, built with
# broadcasts and reductions on the device, and one `apply_householder!` launch
# per column with one thread per active column. Reflectors are applied from the
# left to the augmented matrix [A | I], so the right block finishes as Qᵀ and
# is transposed on the way out.
#
#   prepare_baseline  uploads [A | I]
#   run_baseline!     the k loop             (timed)
#   baseline_factors  Array(B), transpose, triu

using CUDA
using LinearAlgebra

export baseline_factors, prepare_baseline, run_baseline!

function apply_householder!(B, v, k)
    j = k - 1 + (blockIdx().x - 1) * blockDim().x + threadIdx().x   # one thread per active column
    if j <= size(B, 2)
        d = zero(eltype(B))
        for i in 1:length(v)
            @inbounds d += v[i] * B[k+i-1, j]
        end
        for i in 1:length(v)
            @inbounds B[k+i-1, j] -= 2 * d * v[i]
        end
    end
    return
end

function householder_qr_gpu!(B, m, n)
    for k in 1:min(m, n)
        v = B[k:end, k]                  # independent copy on the GPU
        s = norm(v)
        iszero(s) && continue

        v ./= s
        head = @view v[1:1]              # one-element GPU view
        head .+= copysign.(one(s), head)
        v ./= norm(v)

        threads = 64
        blocks = cld(size(B, 2) - k + 1, threads)
        @cuda threads=threads blocks=blocks apply_householder!(B, v, k)
    end

    CUDA.synchronize()
    return B
end

struct BaselineState{T,D}
    m::Int
    n::Int
    B::D
end

function prepare_baseline(A::AbstractMatrix{T}) where {T<:AbstractFloat}
    m, n = size(A)
    B = CuArray(hcat(Matrix{T}(A), Matrix{T}(I, m, m)))
    CUDA.synchronize()
    return BaselineState{T,typeof(B)}(m, n, B)
end

function run_baseline!(state::BaselineState)
    householder_qr_gpu!(state.B, state.m, state.n)
    return state
end

function baseline_factors(state::BaselineState)
    result = Array(state.B)
    n = state.n
    return copy(result[:, n+1:end]'), triu!(result[:, 1:n])
end

end
