#pragma once

// Householder QR on OpenCL, split like the other baselines:
//   prepare  uploads [A | I]                (not timed)
//   run      the k loop, ends in clFinish   (timed)
//   factors  downloads B, builds Q and R    (not timed)
// A is m×n, row-major. Q comes back m×m and R m×n, both row-major, R upper triangular.

#include "../../base/cpp/opencl_run.hpp"

namespace householder_qr_opencl_candidate {

inline std::filesystem::path kernel_path() {
    return std::filesystem::path(__FILE__).parent_path() / "candidate_kernel.cl";
}

template <typename Real>
struct State {
    int m = 0;
    int n = 0;
    int ld = 0;
    Buffer B;
    Buffer v;
    Kernel reflector;
    Kernel apply;
    std::size_t reflector_group = 1;
};

template <typename Real>
State<Real> prepare(const std::vector<Real>& A, int m, int n) {
    State<Real> state;
    state.m = m;
    state.n = n;
    state.ld = n + m;
    std::vector<Real> augmented(static_cast<std::size_t>(m) * state.ld, Real(0));
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            augmented[static_cast<std::size_t>(i) * state.ld + j] = A[static_cast<std::size_t>(i) * n + j];
        }
        augmented[static_cast<std::size_t>(i) * state.ld + n + i] = Real(1);
    }
    state.B = upload<Real>(augmented);
    state.v = allocate<Real>(static_cast<std::size_t>(m));
    cl_program program = cached_program(kernel_path(), real_build_option<Real>());
    state.reflector = make_kernel(program, "make_reflector");
    state.apply = make_kernel(program, "apply_householder");
    state.reflector_group = usable_work_group(state.reflector.get(), 256);
    return state;
}

template <typename Real>
void run(State<Real>& state) {
    const int ncols = state.ld;
    for (int k = 0; k < std::min(state.m, state.n); ++k) {
        set_arg(state.reflector.get(), 0, state.B);
        set_arg(state.reflector.get(), 1, state.v);
        set_arg(state.reflector.get(), 2, state.ld);
        set_arg(state.reflector.get(), 3, k);
        set_arg(state.reflector.get(), 4, state.m);
        launch(state.reflector.get(), state.reflector_group, state.reflector_group);

        set_arg(state.apply.get(), 0, state.B);
        set_arg(state.apply.get(), 1, state.v);
        set_arg(state.apply.get(), 2, state.ld);
        set_arg(state.apply.get(), 3, ncols);
        set_arg(state.apply.get(), 4, k);
        set_arg(state.apply.get(), 5, state.m);
        const std::size_t active = static_cast<std::size_t>(ncols - k);
        launch(state.apply.get(), round_up(active, 64), 64);
    }
    finish();
}

template <typename Real>
void factors(State<Real>& state, std::vector<Real>& Q, std::vector<Real>& R) {
    const std::size_t ld = state.ld;
    const std::vector<Real> B = download<Real>(state.B, static_cast<std::size_t>(state.m) * ld);
    const int m = state.m;
    const int n = state.n;
    Q.assign(static_cast<std::size_t>(m) * m, Real(0));
    R.assign(static_cast<std::size_t>(m) * n, Real(0));
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            Q[static_cast<std::size_t>(i) * m + j] = B[static_cast<std::size_t>(j) * ld + n + i];   // Qᵀ is stored
        }
        for (int j = i; j < n; ++j) {
            R[static_cast<std::size_t>(i) * n + j] = B[static_cast<std::size_t>(i) * ld + j];
        }
    }
}

}  // namespace householder_qr_opencl_candidate
