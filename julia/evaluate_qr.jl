#!/usr/bin/env julia

# Score a Householder QR candidate against its own baseline.
# Correctness is the factorization (A ≈ Q R, Q orthogonal, R upper triangular)
# and a direct match of the candidate factors to the baseline factors.
# The timed region is one factorization, after prepare has copied the matrix.

using Dates
using JSON3
using LinearAlgebra
using Random
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))

function parse_args(args)
    parsed = Dict{String,String}()
    index = 1
    while index <= length(args)
        startswith(args[index], "--") || error("expected option, got $(args[index])")
        index == length(args) && error("missing value for $(args[index])")
        parsed[args[index][3:end]] = args[index + 1]
        index += 2
    end
    return parsed
end

parse_shapes(value) = [
    Tuple(parse.(Int, split(shape, 'x'))) for shape in split(value, ',') if !isempty(shape)
]

const OPTIONS = parse_args(ARGS)
const BACKEND = get(OPTIONS, "backend", "cpu")
BACKEND in ("cpu", "ka") || error("backend must be cpu or ka")

include(joinpath(ROOT, "qr", "base", "julia", BACKEND, "baseline.jl"))
include(joinpath(ROOT, "qr", "optimized", "julia", BACKEND, "candidate.jl"))
using .HouseholderQRBaseline
using .HouseholderQRCandidate
# The scored KernelAbstractions device is the H200. Pass --device cpu to run
# the same kernels on the KernelAbstractions CPU backend.
const REQUESTED_DEVICE = get(OPTIONS, "device", BACKEND == "ka" ? "cuda" : "cpu")
if BACKEND == "ka"
    using KernelAbstractions
    if REQUESTED_DEVICE == "cuda"
        # Load CUDA at top level. Loading it inside select_device would make
        # CUDABackend() a newer world age than this script.
        using CUDA
    end
end

function select_device(backend, requested)
    backend == "cpu" && return nothing
    requested in ("cpu", "auto") && return KernelAbstractions.CPU()
    if requested == "cuda"
        CUDA.functional() || error("CUDA was requested but CUDA.functional() is false")
        return CUDABackend()
    end
    error("unknown QR device $(requested)")
end

const DEVICE = select_device(BACKEND, REQUESTED_DEVICE)

function prepare(which, A)
    if DEVICE === nothing
        return which == :baseline ? prepare_baseline(A) : prepare_candidate(A)
    end
    return which == :baseline ? prepare_baseline(A; backend=DEVICE) : prepare_candidate(A; backend=DEVICE)
end

function factors_of(which, state)
    return which == :baseline ? baseline_factors(state) : candidate_factors(state)
end

function run!(which, state)
    return which == :baseline ? run_baseline!(state) : run_candidate!(state)
end

function residual(A, Q, R)
    scale = max(norm(A), one(real(eltype(Q))))
    orth = norm(Q'Q - I(size(Q, 1)))
    recon = norm(A - Q * R)
    return recon / scale, orth
end

function match_error(Q, R, Qb, Rb)
    max_abs = max(maximum(abs.(Q .- Qb)), maximum(abs.(R .- Rb)))
    denom = max(norm(Qb), norm(Rb), one(eltype(Qb)))
    rel = max(norm(Q - Qb), norm(R - Rb)) / denom
    return max_abs, rel
end

function acceptable(A, Q, R, Qb, Rb, atol, rtol; compare_factors=true)
    recon, orth = residual(A, Q, R)
    max_abs, rel = match_error(Q, R, Qb, Rb)
    m = size(A, 1)
    math_ok = recon <= atol + rtol && orth <= atol + rtol * sqrt(m) && tril(R, -1) == zero(R)
    # A numerically dependent column has no unique null-space basis: the
    # reflector there is built from rounding noise, so two correct
    # reassociations return different Q columns. Those cases are judged on the
    # factorization alone (A = QR, QᵀQ = I, R triangular), not on matching the
    # baseline's Q.
    match_ok = !compare_factors || (
        max_abs <= atol + rtol * max(maximum(abs, Qb), maximum(abs, Rb), one(eltype(Qb))) &&
        rel <= rtol
    )
    return math_ok && match_ok && all(isfinite, Q) && all(isfinite, R), max_abs, rel, recon, orth
end

function on_cuda(device)
    return device !== nothing && nameof(typeof(device)) == :CUDABackend
end

function cuda_elapsed_ms(f)
    cuda = getfield(Main, :CUDA)
    cuda.synchronize()
    start = cuda.CuEvent()
    stop = cuda.CuEvent()
    cuda.record(start)
    f()
    cuda.record(stop)
    cuda.synchronize(stop)
    # CUDA.elapsed reports seconds. cuEventElapsedTime is milliseconds.
    return Float64(cuda.elapsed(start, stop) * 1000)
end

function timed_ms(which, A)
    state = prepare(which, A)
    if on_cuda(DEVICE)
        ms = cuda_elapsed_ms(() -> run!(which, state))
    else
        started = time_ns()
        run!(which, state)
        ms = Float64((time_ns() - started) / 1e6)
    end
    return ms, factors_of(which, state)
end

function correctness_matrix(T, shape, index)
    rng = Random.MersenneTwister(20260918 + index)
    m, n = shape
    A = randn(rng, T, m, n)
    # Same structural cases for Float32 and Float64. An exact zero column must
    # be skipped; a copied column is a numerical null space.
    if (m, n) == (8, 8)
        A[:, 2] .= 0
    elseif (m, n) == (17, 13)
        A[:, 3] .= A[:, 1]
    end
    return A
end

function check_case(A, atol, rtol)
    Qb, Rb = timed_ms(:baseline, A)[2]
    Q, R = timed_ms(:candidate, A)[2]
    # 17x13 has a repeated column (see correctness_matrix): factors are not unique.
    ok, max_abs, rel, recon, orth = acceptable(
        A, Q, R, Qb, Rb, atol, rtol; compare_factors=size(A) != (17, 13),
    )
    return Dict(
        "shape" => [size(A, 1), size(A, 2)],
        "dtype" => string(eltype(A)),
        "correct" => ok,
        "max_abs_error" => max_abs,
        "relative_l2_error" => rel,
        "reconstruction" => recon,
        "orthogonality" => orth,
    )
end

function time_case(A, warmups, repetitions, atol, rtol)
    for _ in 1:warmups
        timed_ms(:baseline, A)
        timed_ms(:candidate, A)
    end
    baseline_samples = Float64[]
    candidate_samples = Float64[]
    Qb = Rb = Q = R = nothing
    for repetition in 1:repetitions
        if isodd(repetition)
            ms, (Qb, Rb) = timed_ms(:baseline, A)
            push!(baseline_samples, ms)
            ms, (Q, R) = timed_ms(:candidate, A)
            push!(candidate_samples, ms)
        else
            ms, (Q, R) = timed_ms(:candidate, A)
            push!(candidate_samples, ms)
            ms, (Qb, Rb) = timed_ms(:baseline, A)
            push!(baseline_samples, ms)
        end
    end
    ok, max_abs, rel, _, _ = acceptable(A, Q, R, Qb, Rb, atol, rtol)
    baseline_median = median(baseline_samples)
    candidate_median = median(candidate_samples)
    return Dict(
        "shape" => [size(A, 1), size(A, 2)],
        "baseline_samples_ms" => baseline_samples,
        "candidate_samples_ms" => candidate_samples,
        "baseline_median_ms" => baseline_median,
        "candidate_median_ms" => candidate_median,
        "baseline_std_ms" => length(baseline_samples) > 1 ? std(baseline_samples) : 0.0,
        "candidate_std_ms" => length(candidate_samples) > 1 ? std(candidate_samples) : 0.0,
        "speedup" => baseline_median / candidate_median,
        "correct" => ok,
        "max_abs_error" => max_abs,
        "relative_l2_error" => rel,
        "timer" => on_cuda(DEVICE) ? "cuda_event" : "cpu_ns",
    )
end

function environment_metadata()
    meta = Dict{String,Any}(
        "hostname" => gethostname(),
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "device" => DEVICE === nothing ? "cpu" : string(typeof(DEVICE)),
        "timer" => on_cuda(DEVICE) ? "cuda_event" : "cpu_ns",
    )
    if on_cuda(DEVICE)
        cuda = getfield(Main, :CUDA)
        meta["gpu_name"] = cuda.name(cuda.device())
        meta["gpu_capability"] = string(cuda.capability(cuda.device()))
    end
    return meta
end

function main()
    correctness_shapes = parse_shapes(get(
        OPTIONS, "correctness-shapes", "1x1,1x4,4x1,3x5,5x3,8x8,17x13",
    ))
    performance_shapes = parse_shapes(get(OPTIONS, "shapes", "128x128,256x256,512x512"))
    warmups = parse(Int, get(OPTIONS, "warmups", "1"))
    repetitions = parse(Int, get(OPTIONS, "repetitions", "3"))
    atol = parse(Float64, get(OPTIONS, "atol", "1e-10"))
    rtol = parse(Float64, get(OPTIONS, "rtol", "1e-8"))
    atol32 = parse(Float64, get(OPTIONS, "float32-atol", "1e-5"))
    rtol32 = parse(Float64, get(OPTIONS, "float32-rtol", "1e-5"))
    output = get(OPTIONS, "output", joinpath(ROOT, "qr", "results", "qr-$(BACKEND).json"))
    candidate_id = get(OPTIONS, "candidate-id", "qr-$(BACKEND)-baseline")
    language = get(OPTIONS, "language", BACKEND == "cpu" ? "julia-cpu" : "julia-ka")
    evaluator_version = "householder-qr-julia-$(BACKEND)-v1"

    started = time()
    correctness = Dict[]
    workloads = Dict[]
    # An exception from the candidate (or baseline) is a scored result, not a
    # crash: the agent needs the stack to fix a bug that the CPU public test
    # cannot reach, such as a CUDA-only code path. Device selection happened at
    # load time, outside this try, so a broken GPU node still crashes the job
    # and leaves the trial resumable instead of blaming the candidate.
    record = try
        index = 0
        for shape in correctness_shapes, (T, this_atol, this_rtol) in (
            (Float64, atol, rtol),
            (Float32, atol32, rtol32),
        )
            index += 1
            push!(correctness, check_case(correctness_matrix(T, shape, index), this_atol, this_rtol))
        end

        rng = Random.MersenneTwister(7)
        for shape in performance_shapes
            A = randn(rng, Float64, shape...)
            push!(workloads, time_case(A, warmups, repetitions, atol, rtol))
        end

        speedups = [row["speedup"] for row in workloads if row["correct"]]
        geomean = isempty(speedups) ? nothing : exp(sum(log, speedups) / length(speedups))
        correct = all(row["correct"] for row in correctness) && all(row["correct"] for row in workloads)
        Dict(
            "schema_version" => "3.0",
            "candidate_id" => candidate_id,
            "language" => language,
            "backend" => BACKEND,
            "evaluator_version" => evaluator_version,
            "created_at" => string(Dates.now(Dates.UTC)),
            "correct" => correct,
            "status" => correct ? "passed" : "failed",
            "geometric_mean_speedup" => geomean,
            "correctness_cases" => correctness,
            "workloads" => workloads,
            "end_to_end_seconds" => time() - started,
            "environment" => environment_metadata(),
            "error" => nothing,
        )
    catch exception
        Dict(
            "schema_version" => "3.0",
            "candidate_id" => candidate_id,
            "language" => language,
            "backend" => BACKEND,
            "evaluator_version" => evaluator_version,
            "created_at" => string(Dates.now(Dates.UTC)),
            "correct" => false,
            "status" => "error",
            "geometric_mean_speedup" => nothing,
            "correctness_cases" => correctness,
            "workloads" => Dict[],
            "end_to_end_seconds" => time() - started,
            "environment" => environment_metadata(),
            "error" => sprint(showerror, exception, catch_backtrace()),
        )
    end
    geomean = record["geometric_mean_speedup"]
    mkpath(dirname(output))
    open(output, "w") do io
        JSON3.write(io, record)
        println(io)
    end
    println(record["status"], " ", candidate_id, " geomean ", geomean)
    record["status"] == "error" && println(record["error"])
    for row in workloads
        println(
            "  ", row["shape"][1], "x", row["shape"][2],
            "  ", round(row["baseline_median_ms"]; digits=2), " / ",
            round(row["candidate_median_ms"]; digits=2), " ms",
            "  ", round(row["speedup"]; digits=3), "x",
            row["correct"] ? "" : "  INCORRECT",
        )
    end
    record["status"] == "passed" || exit(record["status"] == "failed" ? 2 : 1)
    return nothing
end

main()
