#pragma once

// Test matrices, the correctness judgment, and JSON helpers shared by the
// Householder QR OpenCL evaluator and its public test. Matrices are row-major.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace householder_qr {

struct Shape {
    int m = 0;
    int n = 0;
};

inline std::vector<Shape> parse_shapes(const std::string& text) {
    std::vector<Shape> shapes;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (item.empty()) {
            continue;
        }
        Shape shape;
        char separator = 0;
        std::stringstream piece(item);
        piece >> shape.m >> separator >> shape.n;
        shapes.push_back(shape);
    }
    return shapes;
}

// Gaussian entries, the same values in both dtypes. The 8x8 case has an exact
// zero column (0-based column 1), which the reflector loop must skip.
template <typename Real>
std::vector<Real> correctness_matrix(const Shape& shape) {
    std::mt19937_64 generator(20260918ULL + 1000ULL * shape.m + shape.n);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<Real> A(static_cast<std::size_t>(shape.m) * shape.n);
    for (auto& value : A) {
        value = static_cast<Real>(normal(generator));
    }
    if (shape.m == 8 && shape.n == 8) {
        for (int i = 0; i < shape.m; ++i) {
            A[static_cast<std::size_t>(i) * shape.n + 1] = Real(0);
        }
    }
    return A;
}

inline std::vector<double> benchmark_matrix(const Shape& shape) {
    std::mt19937_64 generator(7ULL + 1000ULL * shape.m + shape.n);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> A(static_cast<std::size_t>(shape.m) * shape.n);
    for (auto& value : A) {
        value = normal(generator);
    }
    return A;
}

struct Judgment {
    bool correct = false;
    double max_abs = 0;
    double relative = 0;
    double reconstruction = 0;   // ||A - Q R|| / max(||A||, 1)
    double orthogonality = 0;    // ||Qᵀ Q - I||
};

template <typename Real>
double frobenius(const std::vector<Real>& values) {
    double sum = 0;
    for (Real value : values) {
        sum += static_cast<double>(value) * static_cast<double>(value);
    }
    return std::sqrt(sum);
}

// The candidate's Q and R against the baseline's: finite, right-sized, R exactly
// upper triangular, and every entry within atol + rtol * |baseline|.
template <typename Real>
Judgment judge(
    const std::vector<Real>& A, int m, int n, const std::vector<Real>& Q, const std::vector<Real>& R,
    const std::vector<Real>& Qb, const std::vector<Real>& Rb, double atol, double rtol
) {
    Judgment result;
    result.correct = Q.size() == Qb.size() && R.size() == Rb.size() &&
                     Q.size() == static_cast<std::size_t>(m) * m && R.size() == static_cast<std::size_t>(m) * n;
    if (!result.correct) {
        result.max_abs = result.relative = std::numeric_limits<double>::infinity();
        return result;
    }
    auto compare = [&](const std::vector<Real>& got, const std::vector<Real>& want) {
        double sq_diff = 0;
        double sq_want = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double have = static_cast<double>(got[i]);
            const double need = static_cast<double>(want[i]);
            if (!std::isfinite(have)) {
                result.correct = false;
                result.max_abs = std::numeric_limits<double>::infinity();
                continue;
            }
            const double diff = std::abs(have - need);
            result.max_abs = std::max(result.max_abs, diff);
            if (!(diff <= atol + rtol * std::abs(need))) {
                result.correct = false;
            }
            sq_diff += diff * diff;
            sq_want += need * need;
        }
        // Per factor, as the Julia evaluator does, then the larger of the two.
        const double relative = std::sqrt(sq_diff) / std::max(std::sqrt(sq_want), std::numeric_limits<double>::min());
        result.relative = std::max(result.relative, relative);
    };
    compare(Q, Qb);
    compare(R, Rb);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < std::min(i, n); ++j) {
            if (R[static_cast<std::size_t>(i) * n + j] != Real(0)) {
                result.correct = false;
            }
        }
    }
    // Residuals of the candidate's own factorization, in double.
    double diff_sq = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double product = 0;
            for (int p = 0; p < m; ++p) {
                product += static_cast<double>(Q[static_cast<std::size_t>(i) * m + p]) *
                           static_cast<double>(R[static_cast<std::size_t>(p) * n + j]);
            }
            const double diff = static_cast<double>(A[static_cast<std::size_t>(i) * n + j]) - product;
            diff_sq += diff * diff;
        }
    }
    result.reconstruction = std::sqrt(diff_sq) / std::max(frobenius(A), 1.0);
    double orth_sq = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            double dot = 0;
            for (int p = 0; p < m; ++p) {
                dot += static_cast<double>(Q[static_cast<std::size_t>(p) * m + i]) *
                       static_cast<double>(Q[static_cast<std::size_t>(p) * m + j]);
            }
            const double diff = dot - (i == j ? 1.0 : 0.0);
            orth_sq += diff * diff;
        }
    }
    result.orthogonality = std::sqrt(orth_sq);
    return result;
}

inline double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    return values.size() % 2 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

inline double std_of(const std::vector<double>& values) {
    if (values.size() < 2) {
        return 0.0;
    }
    double mean = 0;
    for (double value : values) {
        mean += value;
    }
    mean /= static_cast<double>(values.size());
    double sum = 0;
    for (double value : values) {
        sum += (value - mean) * (value - mean);
    }
    return std::sqrt(sum / static_cast<double>(values.size() - 1));
}

// JSON number. Infinity and NaN use the tokens Python's json module reads.
inline std::string json_number(double value) {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value < 0 ? "-Infinity" : "Infinity";
    std::ostringstream text;
    text << std::setprecision(17) << value;
    return text.str();
}

inline std::string json_string(const std::string& value) {
    std::string out = "\"";
    for (char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char escape[8];
                    std::snprintf(escape, sizeof(escape), "\\u%04x", c);
                    out += escape;
                } else {
                    out += c;
                }
        }
    }
    return out + "\"";
}

}  // namespace householder_qr
