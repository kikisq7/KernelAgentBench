#pragma once

// CPU Householder QR as supplied: unblocked, explicit Q and R (row-major).

#include <algorithm>
#include <cmath>
#include <vector>

namespace householder_qr_cpu_candidate {

template <typename Real>
struct State {
    int m = 0;
    int n = 0;
    std::vector<Real> A;
    std::vector<Real> Q;
    std::vector<Real> R;
};

template <typename Real>
State<Real> prepare(const std::vector<Real>& A, int m, int n) {
    State<Real> state;
    state.m = m;
    state.n = n;
    state.A = A;
    state.Q.assign(static_cast<std::size_t>(m) * m, Real(0));
    state.R.assign(static_cast<std::size_t>(m) * n, Real(0));
    return state;
}

template <typename Real>
void run(State<Real>& state) {
    const int m = state.m;
    const int n = state.n;
    state.R = state.A;
    state.Q.assign(static_cast<std::size_t>(m) * m, Real(0));
    for (int row = 0; row < m; ++row) {
        state.Q[static_cast<std::size_t>(row) * m + row] = Real(1);
    }

    std::vector<Real> v(static_cast<std::size_t>(m));
    const int limit = std::min(m, n);
    for (int k = 0; k < limit; ++k) {
        const int len = m - k;
        for (int i = 0; i < len; ++i) {
            v[static_cast<std::size_t>(i)] = state.R[static_cast<std::size_t>(k + i) * n + k];
        }
        Real ss = 0;
        for (int i = 0; i < len; ++i) {
            ss += v[static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(i)];
        }
        const Real s = std::sqrt(ss);
        if (s == Real(0)) {
            continue;
        }
        for (int i = 0; i < len; ++i) {
            v[static_cast<std::size_t>(i)] /= s;
        }
        v[0] += std::copysign(Real(1), v[0]);
        Real vn = 0;
        for (int i = 0; i < len; ++i) {
            vn += v[static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(i)];
        }
        vn = std::sqrt(vn);
        for (int i = 0; i < len; ++i) {
            v[static_cast<std::size_t>(i)] /= vn;
        }

        for (int col = k; col < n; ++col) {
            Real dot = 0;
            for (int i = 0; i < len; ++i) {
                dot += v[static_cast<std::size_t>(i)] *
                       state.R[static_cast<std::size_t>(k + i) * n + col];
            }
            const Real scale = Real(2) * dot;
            for (int i = 0; i < len; ++i) {
                state.R[static_cast<std::size_t>(k + i) * n + col] -= scale * v[static_cast<std::size_t>(i)];
            }
        }
        for (int row = 0; row < m; ++row) {
            Real dot = 0;
            for (int i = 0; i < len; ++i) {
                dot += state.Q[static_cast<std::size_t>(row) * m + k + i] * v[static_cast<std::size_t>(i)];
            }
            const Real scale = Real(2) * dot;
            for (int i = 0; i < len; ++i) {
                state.Q[static_cast<std::size_t>(row) * m + k + i] -= scale * v[static_cast<std::size_t>(i)];
            }
        }
    }

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n && col < row; ++col) {
            state.R[static_cast<std::size_t>(row) * n + col] = Real(0);
        }
    }
}

template <typename Real>
void factors(State<Real>& state, std::vector<Real>& Q, std::vector<Real>& R) {
    Q = state.Q;
    R = state.R;
}

}  // namespace householder_qr_cpu_candidate