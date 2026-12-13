module HouseholderQRCandidate

# CPU Householder QR as supplied: unblocked, with an explicit full Q.
# A = Q * R, Q is m×m and orthogonal, R is m×n and upper triangular.
# The reflector is the stable choice H x = -sign(x_1) ||x|| e_1.
# A zero active column is left unchanged.
# householder_qr is the supplied function, line for line.

using LinearAlgebra

export candidate_factors, prepare_candidate, run_candidate!

function householder_qr(A::AbstractMatrix{T}) where {T<:Real}
    R = Matrix{float(T)}(A)
    m, n = size(R)
    Q = Matrix{eltype(R)}(I, m, m)

    for k in 1:min(m, n)
        v = R[k:end, k]                  # copy the active column
        s = norm(v)
        iszero(s) && continue

        v ./= s
        v[1] += copysign(one(s), v[1])   # avoid cancellation
        v ./= norm(v)

        B = @view R[k:end, k:end]
        U = @view Q[:, k:end]
        B .-= 2 .* (v * (v' * B))        # R ← H R
        U .-= 2 .* ((U * v) * v')        # Q ← Q H
    end

    return Q, triu!(R)
end

mutable struct CandidateState{T}
    A::Matrix{T}
    Q::Matrix{T}
    R::Matrix{T}
end

function prepare_candidate(A::AbstractMatrix{<:Real})
    M = Matrix{float(eltype(A))}(A)
    m, n = size(M)
    T = eltype(M)
    return CandidateState(M, Matrix{T}(undef, m, m), Matrix{T}(undef, m, n))
end

function run_candidate!(state::CandidateState)
    state.Q, state.R = householder_qr(state.A)
    return state
end

candidate_factors(state::CandidateState) = state.Q, state.R

end
