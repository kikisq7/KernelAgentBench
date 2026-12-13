// Public correctness test for the OpenCL Householder QR candidate.
// The candidate must match the baseline in Float64 and Float32, and the
// baseline must itself be a QR factorization (A = Q R, QᵀQ = I). On a machine
// with no OpenCL GPU that has double precision the test is skipped, as the 3D
// OpenCL test is.

#include "../qr/base/cpp/baseline_opencl.hpp"
#include "../qr/optimized/cpp/candidate_opencl.hpp"
#include "householder_qr/common.hpp"

#include <iostream>

using householder_qr::Shape;

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

template <typename Real>
void check_shape(const Shape& shape, const char* dtype) {
    const bool single = sizeof(Real) == sizeof(float);
    const double atol = single ? 1e-5 : 1e-10;
    const double rtol = single ? 1e-5 : 1e-8;
    const std::vector<Real> A = householder_qr::correctness_matrix<Real>(shape);

    auto base_state = householder_qr_opencl_baseline::prepare<Real>(A, shape.m, shape.n);
    householder_qr_opencl_baseline::run(base_state);
    std::vector<Real> Qb, Rb;
    householder_qr_opencl_baseline::factors(base_state, Qb, Rb);

    auto cand_state = householder_qr_opencl_candidate::prepare<Real>(A, shape.m, shape.n);
    householder_qr_opencl_candidate::run(cand_state);
    std::vector<Real> Q, R;
    householder_qr_opencl_candidate::factors(cand_state, Q, R);

    const std::string label =
        std::string(dtype) + " " + std::to_string(shape.m) + "x" + std::to_string(shape.n);
    const auto against_baseline = householder_qr::judge<Real>(A, shape.m, shape.n, Q, R, Qb, Rb, atol, rtol);
    expect(against_baseline.correct, label + ": candidate differs from baseline (max abs " +
                                         std::to_string(against_baseline.max_abs) + ")");
    // The baseline is a factorization: A = Q R and QᵀQ = I, to a tolerance that
    // depends on the dtype and the size.
    const auto self = householder_qr::judge<Real>(A, shape.m, shape.n, Qb, Rb, Qb, Rb, atol, rtol);
    const double bound = (single ? 1e-5 : 1e-10) * std::max(1, shape.m) * 10;
    expect(self.reconstruction <= bound, label + ": baseline A != Q R (" + std::to_string(self.reconstruction) + ")");
    expect(self.orthogonality <= bound, label + ": baseline Q not orthogonal (" + std::to_string(self.orthogonality) + ")");
}

}  // namespace

int main() {
    try {
        try {
            OpenCLState::instance();
        } catch (const std::exception& error) {
            std::cout << "[ Info ] " << error.what() << "; OpenCL QR tests skipped\n";
            return 0;
        }
        const std::vector<Shape> shapes = {
            {1, 1}, {1, 4}, {4, 1}, {3, 5}, {5, 3}, {8, 8}, {17, 13}, {6, 4}, {33, 20}, {20, 33}, {64, 64},
        };
        for (const Shape& shape : shapes) {
            check_shape<double>(shape, "Float64");
            check_shape<float>(shape, "Float32");
        }
        if (failures == 0) {
            std::cout << "OpenCL Householder QR candidate matches the baseline\n";
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
