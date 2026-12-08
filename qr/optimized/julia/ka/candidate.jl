module HouseholderQRCandidate

# Same unblocked Householder QR as the CPU baseline, on a KernelAbstractions
# backend. Reflectors are applied from the left to the augmented matrix
# [A | I], so the right block finishes as Qᵀ and is transposed on the way out.
#
# Three corrections to the submitted kernel:
# * `v` is an owning copy. The launch writes column k of B, which is where v
#   was read from.
# * The column norm is brought back to the host before the zero-column branch.
#   A device scalar is not a Julia branch condition.
# * The kernel takes the reflector length as an integer. `eachindex` on a
#   device vector is not valid in a KernelAbstractions kernel.
# * `@index(Global, Linear)` is its own statement. Adding the column offset in
#   the same expression is not rewritten by this KernelAbstractions version,
#   so every thread would see a missing index.

using KernelAbstractions
using LinearAlgebra

export candidate_factors, prepare_candidate, run_candidate!

@kernel function apply_householder!(B, v, k, vlen)
    # @index must be the whole right-hand side. This KernelAbstractions version
    # only rewrites that form, so folding the column offset into the same
    # expression drops the thread index on the CPU backend.
    j0 = @index(Global, Linear)
    j = k - 1 + j0

    d = zero(eltype(B))
    for i in 1:vlen
        d += v[i] * B[k + i - 1, j]
    end

    for i in 1:vlen
        B[k + i - 1, j] -= 2 * d * v[i]
    end
end

function _to_device(backend, host::AbstractArray{T}) where {T}
    device = KernelAbstractions.allocate(backend, T, size(host)...)
    KernelAbstractions.copyto!(backend, device, host)
    KernelAbstractions.synchronize(backend)
    return device
end

function _host_scalar(value)
    value isa Number && return value
    return only(Array(value))
end

function householder_qr_gpu(A::Matrix{T}, backend) where {T<:AbstractFloat}
    m, n = size(A)
    B = _to_device(backend, hcat(A, Matrix{T}(I, m, m)))
    apply! = apply_householder!(backend, 64)

    for k in 1:min(m, n)
        # The previous launch writes B. Finish it before reading column k.
        KernelAbstractions.synchronize(backend)
        v = copy(B[k:end, k])
        s = T(_host_scalar(norm(v)))
        iszero(s) && continue

        v ./= s
        head = @view v[1:1]
        head .+= copysign.(one(s), head)
        v ./= T(_host_scalar(norm(v)))

        apply!(B, v, k, length(v); ndrange=size(B, 2) - k + 1)
    end

    KernelAbstractions.synchronize(backend)
    result = Array(B)
    return copy(result[:, n + 1:end]'), triu!(result[:, 1:n])
end

mutable struct CandidateState{T,B}
    A::Matrix{T}
    backend::B
    Q::Matrix{T}
    R::Matrix{T}
end

function prepare_candidate(A::AbstractMatrix{<:AbstractFloat}; backend=KernelAbstractions.CPU())
    M = Matrix{eltype(A)}(A)
    m, n = size(M)
    T = eltype(M)
    return CandidateState(M, backend, Matrix{T}(undef, m, m), Matrix{T}(undef, m, n))
end

function run_candidate!(state::CandidateState)
    state.Q, state.R = householder_qr_gpu(state.A, state.backend)
    return state
end

candidate_factors(state::CandidateState) = state.Q, state.R

end
