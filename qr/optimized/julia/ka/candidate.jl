module HouseholderQRCandidate

# GPU Householder QR as supplied, on a KernelAbstractions backend.
# Reflectors are applied from the left to the augmented matrix [A | I], so the
# right block finishes as Qᵀ and is transposed on the way out.
#
# The supplied householder_qr_gpu(A, to_device) is split along the same
# prepare / run / fields lines as the Gray-Scott baselines:
#   prepare_candidate  uploads [A | I]          (the supplied `to_device` line)
#   run_candidate!     the supplied k loop      (timed)
#   candidate_factors  Array(B), transpose, triu (the supplied return lines)
# Only the timed region changed: the host-device copies are no longer in it,
# as in the 2D and 3D Gray-Scott evaluators.
#
# One line differs from the supplied kernel. It wrote
#   j = k - 1 + @index(Global, Linear)
# KernelAbstractions 0.9 only rewrites @index when it is the whole right-hand
# side, so on the CPU backend that line is a MethodError. It is split in two.

using LinearAlgebra
using KernelAbstractions

export candidate_factors, prepare_candidate, run_candidate!

@kernel function apply_householder!(B, v, k)
    j0 = @index(Global, Linear)          # one thread per active column
    j = k - 1 + j0

    d = zero(eltype(B))
    for i in eachindex(v)
        d += v[i] * B[k+i-1, j]
    end

    for i in eachindex(v)
        B[k+i-1, j] -= 2 * d * v[i]
    end
end

function householder_qr_gpu!(B, m, n)
    backend = get_backend(B)
    apply! = apply_householder!(backend, 64)

    for k in 1:min(m, n)
        v = B[k:end, k]                  # independent copy on the GPU
        s = norm(v)
        iszero(s) && continue

        v ./= s
        head = @view v[1:1]              # one-element GPU view
        head .+= copysign.(one(s), head)
        v ./= norm(v)

        apply!(B, v, k; ndrange=size(B, 2) - k + 1)
    end

    KernelAbstractions.synchronize(backend)
    return B
end

function to_device(backend, host::AbstractArray{T}) where {T}
    device = KernelAbstractions.allocate(backend, T, size(host)...)
    KernelAbstractions.copyto!(backend, device, host)
    KernelAbstractions.synchronize(backend)
    return device
end

struct CandidateState{T,D}
    m::Int
    n::Int
    B::D
end

function prepare_candidate(A::AbstractMatrix{T}; backend=KernelAbstractions.CPU()) where {T<:AbstractFloat}
    m, n = size(A)
    B = to_device(backend, hcat(Matrix{T}(A), Matrix{T}(I, m, m)))
    return CandidateState{T,typeof(B)}(m, n, B)
end

function run_candidate!(state::CandidateState)
    householder_qr_gpu!(state.B, state.m, state.n)
    return state
end

function candidate_factors(state::CandidateState)
    result = Array(state.B)
    n = state.n
    return copy(result[:, n+1:end]'), triu!(result[:, 1:n])
end

end
