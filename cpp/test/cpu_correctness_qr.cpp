#include "../qr/base/cpp/cpu/baseline.hpp"
#include "../qr/base/cpp/cpu/threads.hpp"
#include "../qr/optimized/cpp/cpu/candidate.hpp"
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

    auto base_state = householder_qr_cpu_baseline::prepare<Real>(A, shape.m, shape.n);
    householder_qr_cpu_baseline::run(base_state);
    std::vector<Real> Qb, Rb;
    householder_qr_cpu_baseline::factors(base_state, Qb, Rb);

    auto cand_state = householder_qr_cpu_candidate::prepare<Real>(A, shape.m, shape.n);
    householder_qr_cpu_candidate::run(cand_state);
    std::vector<Real> Q, R;
    householder_qr_cpu_candidate::factors(cand_state, Q, R);

    const std::string label =
        std::string(dtype) + " " + std::to_string(shape.m) + "x" + std::to_string(shape.n);
    const auto against_baseline = householder_qr::judge<Real>(A, shape.m, shape.n, Q, R, Qb, Rb, atol, rtol);
    expect(against_baseline.correct, label + ": candidate differs from baseline");
    const auto self = householder_qr::judge<Real>(A, shape.m, shape.n, Qb, Rb, Qb, Rb, atol, rtol);
    const double bound = (single ? 1e-5 : 1e-10) * std::max(1, shape.m) * 10;
    expect(self.reconstruction <= bound, label + ": baseline A != Q R");
    expect(self.orthogonality <= bound, label + ": baseline Q not orthogonal");
}

}  // namespace

int main() {
    try {
        cpu_thread_count() = 4;
        const std::vector<Shape> shapes = {
            {1, 1}, {1, 4}, {4, 1}, {3, 5}, {5, 3}, {8, 8}, {17, 13}, {6, 4}, {33, 20}, {20, 33}, {64, 64},
        };
        for (const Shape& shape : shapes) {
            check_shape<double>(shape, "Float64");
            check_shape<float>(shape, "Float32");
        }
        if (failures == 0) {
            std::cout << "CPU Householder QR candidate matches the baseline\n";
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}