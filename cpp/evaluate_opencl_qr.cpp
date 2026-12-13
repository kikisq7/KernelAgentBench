// Scores an OpenCL Householder QR candidate against its baseline, the same way
// julia/evaluate_qr.jl and python/evaluate_qr.py do:
// * prepare puts A on the device; run is the timed factorization; factors
//   brings Q and R back. Only run is inside the timer.
// * Correctness is a hard gate in Float32 and Float64 against the baseline's Q
//   and R, plus exact upper-triangular R. Timed runs only happen when every
//   correctness case passes. The last timed run of each size is checked again.
// * The timer is the host clock around run, which ends in clFinish.
// Exit status: 0 passed, 2 failed correctness, 1 error, 3 no OpenCL device (no result file).

#include "../qr/base/cpp/baseline_opencl.hpp"
#include "../qr/optimized/cpp/candidate_opencl.hpp"
#include "householder_qr/common.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <map>

using householder_qr::Judgment;
using householder_qr::Shape;

namespace {

struct Options {
    std::string candidate_id = "manual";
    std::string output = "result.json";
    std::string language = "cpp";
    std::string dtype = "Float64";
    std::vector<Shape> shapes = {{256, 256}, {512, 512}, {1024, 1024}};
    std::vector<Shape> correctness_shapes = {{1, 1}, {1, 4}, {4, 1}, {3, 5}, {5, 3}, {8, 8}, {17, 13}};
    std::vector<std::string> correctness_dtypes = {"Float32", "Float64"};
    int warmups = 1;
    int repetitions = 3;
    double atol = 1e-10;
    double rtol = 1e-8;
    double compile_seconds = 0;
};

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> items;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) items.push_back(item);
    }
    return items;
}

Options parse_options(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int index = 1; index + 1 < argc; index += 2) {
        args[std::string(argv[index]).substr(2)] = argv[index + 1];
    }
    Options options;
    if (args.count("candidate-id")) options.candidate_id = args["candidate-id"];
    if (args.count("output")) options.output = args["output"];
    if (args.count("language")) options.language = args["language"];
    if (args.count("dtype")) options.dtype = args["dtype"];
    if (args.count("shapes")) options.shapes = householder_qr::parse_shapes(args["shapes"]);
    if (args.count("correctness-shapes")) {
        options.correctness_shapes = householder_qr::parse_shapes(args["correctness-shapes"]);
    }
    if (args.count("correctness-dtypes")) options.correctness_dtypes = split(args["correctness-dtypes"]);
    if (args.count("warmups")) options.warmups = std::stoi(args["warmups"]);
    if (args.count("repetitions")) options.repetitions = std::stoi(args["repetitions"]);
    if (args.count("atol")) options.atol = std::stod(args["atol"]);
    if (args.count("rtol")) options.rtol = std::stod(args["rtol"]);
    if (args.count("compile-seconds")) options.compile_seconds = std::stod(args["compile-seconds"]);
    return options;
}

double milliseconds_since(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

template <typename Real>
struct Pair {
    std::vector<Real> Q, R;
};

template <typename Real>
Pair<Real> baseline_factorization(const std::vector<Real>& A, int m, int n) {
    auto state = householder_qr_opencl_baseline::prepare<Real>(A, m, n);
    householder_qr_opencl_baseline::run(state);
    Pair<Real> out;
    householder_qr_opencl_baseline::factors(state, out.Q, out.R);
    return out;
}

template <typename Real>
Pair<Real> candidate_factorization(const std::vector<Real>& A, int m, int n) {
    auto state = householder_qr_opencl_candidate::prepare<Real>(A, m, n);
    householder_qr_opencl_candidate::run(state);
    Pair<Real> out;
    householder_qr_opencl_candidate::factors(state, out.Q, out.R);
    return out;
}

template <typename Real>
std::string correctness_case(
    const Shape& shape, const char* dtype, double atol, double rtol, bool& correct
) {
    const std::vector<Real> A = householder_qr::correctness_matrix<Real>(shape);
    const Pair<Real> base = baseline_factorization<Real>(A, shape.m, shape.n);
    const Pair<Real> cand = candidate_factorization<Real>(A, shape.m, shape.n);
    const Judgment judgment = householder_qr::judge<Real>(A, shape.m, shape.n, cand.Q, cand.R, base.Q, base.R, atol, rtol);
    correct = correct && judgment.correct;
    std::ostringstream out;
    out << "{\"dtype\":\"" << dtype << "\",\"shape\":[" << shape.m << ',' << shape.n << "],\"correct\":"
        << (judgment.correct ? "true" : "false") << ",\"atol\":" << householder_qr::json_number(atol)
        << ",\"rtol\":" << householder_qr::json_number(rtol)
        << ",\"max_abs_error\":" << householder_qr::json_number(judgment.max_abs)
        << ",\"relative_l2_error\":" << householder_qr::json_number(judgment.relative)
        << ",\"reconstruction\":" << householder_qr::json_number(judgment.reconstruction)
        << ",\"orthogonality\":" << householder_qr::json_number(judgment.orthogonality) << '}';
    return out.str();
}

struct Workload {
    std::string json;
    double speedup = 0;
    bool correct = false;
};

Workload benchmark_workload(const Shape& shape, const Options& options) {
    const std::vector<double> A = householder_qr::benchmark_matrix(shape);
    auto timed_baseline = [&](auto& state) {
        const auto tick = std::chrono::steady_clock::now();
        householder_qr_opencl_baseline::run(state);
        return milliseconds_since(tick);
    };
    auto timed_candidate = [&](auto& state) {
        const auto tick = std::chrono::steady_clock::now();
        householder_qr_opencl_candidate::run(state);
        return milliseconds_since(tick);
    };
    for (int i = 0; i < options.warmups; ++i) {
        auto b = householder_qr_opencl_baseline::prepare<double>(A, shape.m, shape.n);
        auto c = householder_qr_opencl_candidate::prepare<double>(A, shape.m, shape.n);
        timed_baseline(b);
        timed_candidate(c);
    }
    std::vector<double> baseline_samples;
    std::vector<double> candidate_samples;
    householder_qr_opencl_baseline::State<double> last_baseline;
    householder_qr_opencl_candidate::State<double> last_candidate;
    for (int repetition = 0; repetition < options.repetitions; ++repetition) {
        auto b = householder_qr_opencl_baseline::prepare<double>(A, shape.m, shape.n);
        auto c = householder_qr_opencl_candidate::prepare<double>(A, shape.m, shape.n);
        if (repetition % 2 == 0) {
            baseline_samples.push_back(timed_baseline(b));
            candidate_samples.push_back(timed_candidate(c));
        } else {
            candidate_samples.push_back(timed_candidate(c));
            baseline_samples.push_back(timed_baseline(b));
        }
        last_baseline = std::move(b);
        last_candidate = std::move(c);
    }
    // Readback is not timed. It is recorded so work moved out of run into
    // factors shows up.
    Pair<double> base;
    Pair<double> cand;
    auto tick = std::chrono::steady_clock::now();
    householder_qr_opencl_baseline::factors(last_baseline, base.Q, base.R);
    const double baseline_factors_ms = milliseconds_since(tick);
    tick = std::chrono::steady_clock::now();
    householder_qr_opencl_candidate::factors(last_candidate, cand.Q, cand.R);
    const double candidate_factors_ms = milliseconds_since(tick);
    const Judgment judgment = householder_qr::judge<double>(
        A, shape.m, shape.n, cand.Q, cand.R, base.Q, base.R, options.atol, options.rtol
    );
    const double baseline_median = householder_qr::median_of(baseline_samples);
    const double candidate_median = householder_qr::median_of(candidate_samples);
    Workload workload;
    workload.speedup = baseline_median / candidate_median;
    workload.correct = judgment.correct;
    auto list = [](const std::vector<double>& values) {
        std::ostringstream out;
        out << '[';
        for (std::size_t i = 0; i < values.size(); ++i) {
            out << (i ? "," : "") << householder_qr::json_number(values[i]);
        }
        out << ']';
        return out.str();
    };
    std::ostringstream out;
    out << "{\"shape\":[" << shape.m << ',' << shape.n << "],\"baseline_samples_ms\":" << list(baseline_samples)
        << ",\"candidate_samples_ms\":" << list(candidate_samples)
        << ",\"baseline_median_ms\":" << householder_qr::json_number(baseline_median)
        << ",\"candidate_median_ms\":" << householder_qr::json_number(candidate_median)
        << ",\"baseline_std_ms\":" << householder_qr::json_number(householder_qr::std_of(baseline_samples))
        << ",\"candidate_std_ms\":" << householder_qr::json_number(householder_qr::std_of(candidate_samples))
        << ",\"baseline_factors_ms\":" << householder_qr::json_number(baseline_factors_ms)
        << ",\"candidate_factors_ms\":" << householder_qr::json_number(candidate_factors_ms)
        << ",\"speedup\":" << householder_qr::json_number(workload.speedup)
        << ",\"correct\":" << (judgment.correct ? "true" : "false")
        << ",\"max_abs_error\":" << householder_qr::json_number(judgment.max_abs)
        << ",\"relative_l2_error\":" << householder_qr::json_number(judgment.relative)
        << ",\"timer\":\"host_clock_after_finish\"}";
    workload.json = out.str();
    return workload;
}

std::string device_name() {
    char name[256] = {0};
    clGetDeviceInfo(OpenCLState::instance().device, CL_DEVICE_NAME, sizeof(name) - 1, name, nullptr);
    return name;
}

void write_result(
    const Options& options, const char* status, bool correct, const std::string& cases, const std::string& workloads,
    double speedup, bool has_speedup, double end_to_end, const std::string& environment, const std::string& error
) {
    const std::filesystem::path path(options.output);
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    out << "{\"schema_version\":\"3.0\",\"candidate_id\":" << householder_qr::json_string(options.candidate_id)
        << ",\"language\":" << householder_qr::json_string(options.language)
        << ",\"backend\":\"opencl\",\"evaluator_version\":\"householder-qr-cpp-opencl-v1\",\"status\":\"" << status
        << "\",\"correct\":" << (correct ? "true" : "false") << ",\"correctness_cases\":" << cases
        << ",\"workloads\":" << workloads << ",\"geometric_mean_speedup\":"
        << (has_speedup ? householder_qr::json_number(speedup) : "null")
        << ",\"compile_seconds\":" << householder_qr::json_number(options.compile_seconds)
        << ",\"end_to_end_seconds\":" << householder_qr::json_number(end_to_end)
        << ",\"environment\":" << environment << ",\"error\":"
        << (error.empty() ? "null" : householder_qr::json_string(error)) << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    const auto started = std::chrono::steady_clock::now();
    Options options;
    std::string environment = "{}";
    try {
        options = parse_options(argc, argv);
        if (options.dtype != "Float64") throw std::runtime_error("timed runs are Float64");
        if (options.correctness_dtypes.empty()) throw std::runtime_error("correctness-dtypes is empty");
        // A node whose GPU does not come up crashes the job, which leaves the
        // trial resumable, instead of recording an error against the candidate.
        try {
            OpenCLState::instance();
        } catch (const std::exception& exception) {
            std::cerr << "OpenCL device unavailable: " << exception.what() << '\n';
            return 3;
        }
        environment = "{\"backend\":\"opencl\",\"device\":" + householder_qr::json_string(device_name()) + "}";

        std::ostringstream cases;
        cases << '[';
        bool first = true;
        bool correct = true;
        for (const std::string& dtype : options.correctness_dtypes) {
            if (dtype != "Float32" && dtype != "Float64") throw std::runtime_error("unknown dtype " + dtype);
            const bool single = dtype == "Float32";
            const double atol = single ? 1e-5 : options.atol;
            const double rtol = single ? 1e-5 : options.rtol;
            for (const Shape& shape : options.correctness_shapes) {
                const std::string item = single
                    ? correctness_case<float>(shape, "Float32", atol, rtol, correct)
                    : correctness_case<double>(shape, "Float64", atol, rtol, correct);
                cases << (first ? "" : ",") << item;
                first = false;
            }
        }
        cases << ']';

        std::ostringstream workloads;
        workloads << '[';
        double log_speedup = 0;
        int count = 0;
        if (correct) {
            bool first_workload = true;
            for (const Shape& shape : options.shapes) {
                const Workload workload = benchmark_workload(shape, options);
                correct = correct && workload.correct;
                log_speedup += std::log(workload.speedup);
                ++count;
                workloads << (first_workload ? "" : ",") << workload.json;
                first_workload = false;
            }
        }
        workloads << ']';
        const bool has_speedup = correct && count > 0;
        write_result(
            options, correct ? "passed" : "failed", correct, cases.str(), workloads.str(),
            has_speedup ? std::exp(log_speedup / count) : 0.0, has_speedup,
            milliseconds_since(started) / 1000.0, environment, ""
        );
        std::cout << options.output << '\n';
        return correct ? 0 : 2;
    } catch (const std::exception& exception) {
        // A candidate exception is a scored result: the agent needs the message,
        // for example an OpenCL build log.
        write_result(options, "error", false, "[]", "[]", 0.0, false, milliseconds_since(started) / 1000.0,
                     environment, exception.what());
        std::cerr << exception.what() << '\n';
        return 1;
    }
}
