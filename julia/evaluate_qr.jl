#!/usr/bin/env julia

# Score a Householder QR candidate against its own baseline, the same way
# evaluate_3d.jl scores Gray-Scott:
# * prepare_* puts A on the device; run_* is the timed factorization;
#   *_factors brings Q and R back. Only run_* is inside the timer.
# * Correctness is a hard gate, in Float32 and Float64, against the baseline's
#   Q and R (isapprox, per-dtype tolerance), plus exact upper-triangular R.
#   Timed runs only happen when every correctness case passes.
# * The last timed run of each size is checked again in Float64.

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
BACKEND in ("cpu", "ka", "cuda") || error("backend must be cpu, ka, or cuda")
# The scored KernelAbstractions device is the H200. --device cpu runs the same
# kernels on the KernelAbstractions CPU backend.
# The cuda backend is CUDA.jl kernels and always runs on the GPU.
const REQUESTED_DEVICE = lowercase(get(OPTIONS, "device", BACKEND == "cpu" ? "cpu" : "cuda"))
BACKEND == "cuda" && REQUESTED_DEVICE != "cuda" && error("the cuda backend needs --device cuda")

if BACKEND in ("ka", "cuda")
    using KernelAbstractions
    if REQUESTED_DEVICE in ("cuda", "auto")
        # Top level, so CUDABackend() is not a newer world age than this script.
        using CUDA
    end
end
include(joinpath(ROOT, "qr", "base", "julia", BACKEND, "baseline.jl"))
include(joinpath(ROOT, "qr", "optimized", "julia", BACKEND, "candidate.jl"))
using .HouseholderQRBaseline
using .HouseholderQRCandidate

# Device selection is outside the scoring try below. A node whose GPU does not
# come up crashes the job, which leaves the trial resumable, instead of
# recording an error against the candidate.
function select_device()
    BACKEND == "cpu" && return nothing
    REQUESTED_DEVICE == "cpu" && return KernelAbstractions.CPU()
    if REQUESTED_DEVICE in ("cuda", "auto")
        CUDA.functional() || error("CUDA was requested but CUDA.functional() is false")
        return CUDABackend()
    end
    error("unknown QR device $(REQUESTED_DEVICE)")
end

const DEVICE = select_device()
on_cuda() = DEVICE !== nothing && nameof(typeof(DEVICE)) == :CUDABackend
timer_name() = on_cuda() ? "cuda_event" : "cpu_ns"

# Only the KernelAbstractions candidates take a backend; CUDA.jl ones are on the GPU by construction.
prepare(which, A) = BACKEND != "ka" ?
    (which == :baseline ? prepare_baseline(A) : prepare_candidate(A)) :
    (which == :baseline ? prepare_baseline(A; backend=DEVICE) : prepare_candidate(A; backend=DEVICE))
run!(which, state) = which == :baseline ? run_baseline!(state) : run_candidate!(state)
factors(which, state) = which == :baseline ? baseline_factors(state) : candidate_factors(state)

function synchronize_device()
    DEVICE === nothing && return nothing
    KernelAbstractions.synchronize(DEVICE)
    return nothing
end

# Same shape as timing_gpu.jl's timed_run!: CUDA events on the H200, the host
# clock after a device synchronize everywhere else.
function timed_run!(which, state)
    synchronize_device()
    if on_cuda()
        # CUDA.@elapsed, written out: the macro cannot expand when CUDA is not loaded.
        cuda = getfield(Main, :CUDA)
        start, stop = cuda.CuEvent(), cuda.CuEvent()
        cuda.record(start)
        run!(which, state)
        cuda.record(stop)
        cuda.synchronize(stop)
        return Float64(cuda.elapsed(start, stop) * 1000)
    end
    started = time_ns()
    run!(which, state)
    synchronize_device()
    return Float64((time_ns() - started) / 1e6)
end

function host_factors(which, state)
    synchronize_device()
    Q, R = factors(which, state)
    return Array(Q), Array(R)
end

function run_both(A)
    baseline_state = prepare(:baseline, A)
    candidate_state = prepare(:candidate, A)
    run!(:baseline, baseline_state)
    run!(:candidate, candidate_state)
    return host_factors(:baseline, baseline_state), host_factors(:candidate, candidate_state)
end

function errors(Q, R, Qb, Rb)
    max_abs = max(maximum(abs.(Q .- Qb); init=0.0), maximum(abs.(R .- Rb); init=0.0))
    relative = max(
        norm(Q - Qb) / max(norm(Qb), floatmin(Float64)),
        norm(R - Rb) / max(norm(Rb), floatmin(Float64)),
    )
    return Float64(max_abs), Float64(relative)
end

function matches(A, Q, R, Qb, Rb, atol, rtol)
    m, n = size(A)
    T = eltype(A)
    return eltype(Q) == T && eltype(R) == T &&
           size(Q) == (m, m) && size(R) == (m, n) &&
           all(isfinite, Q) && all(isfinite, R) &&
           all(iszero, tril(R, -1)) &&
           isapprox(Q, Qb; atol=atol, rtol=rtol) &&
           isapprox(R, Rb; atol=atol, rtol=rtol)
end

function factorization_residuals(A, Q, R)
    scale = max(norm(A), one(eltype(A)))
    return Float64(norm(A - Q * R) / scale), Float64(norm(Q'Q - I(size(Q, 1))))
end

# Gaussian entries, the same values in both dtypes. The 8x8 case has an exact
# zero column, which the reflector loop must skip.
function correctness_matrix(shape, dtype)
    m, n = shape
    A = randn(MersenneTwister(20260918 + 1000m + n), Float64, m, n)
    (m, n) == (8, 8) && (A[:, 2] .= 0)
    return dtype.(A)
end

function parse_dtypes(text)
    names = filter(!isempty, split(text, ','))
    isempty(names) && error("correctness-dtypes is empty")
    return map(names) do name
        name == "Float32" && return Float32
        name == "Float64" && return Float64
        error("unknown dtype $name")
    end
end

function candidate_correctness(shapes, atol, rtol, dtypes)
    cases = []
    for dtype in dtypes, shape in shapes
        case_atol = dtype == Float32 ? 1e-5 : atol
        case_rtol = dtype == Float32 ? 1e-5 : rtol
        A = correctness_matrix(shape, dtype)
        (Qb, Rb), (Q, R) = run_both(A)
        max_abs, relative = errors(Q, R, Qb, Rb)
        reconstruction, orthogonality = factorization_residuals(A, Q, R)
        push!(cases, Dict(
            "dtype" => string(dtype), "shape" => collect(shape),
            "correct" => matches(A, Q, R, Qb, Rb, case_atol, case_rtol),
            "atol" => case_atol, "rtol" => case_rtol,
            "max_abs_error" => max_abs, "relative_l2_error" => relative,
            "reconstruction" => reconstruction, "orthogonality" => orthogonality,
        ))
    end
    return all(case["correct"] for case in cases), cases
end

function benchmark_workload(shape, warmups, repetitions, atol, rtol)
    A = randn(MersenneTwister(7 + 1000shape[1] + shape[2]), Float64, shape...)
    for _ in 1:warmups
        timed_run!(:baseline, prepare(:baseline, A))
        timed_run!(:candidate, prepare(:candidate, A))
    end
    baseline_samples = Float64[]
    candidate_samples = Float64[]
    last_baseline = last_candidate = nothing
    for repetition in 1:repetitions
        baseline_state = prepare(:baseline, A)
        candidate_state = prepare(:candidate, A)
        if isodd(repetition)
            push!(baseline_samples, timed_run!(:baseline, baseline_state))
            push!(candidate_samples, timed_run!(:candidate, candidate_state))
        else
            push!(candidate_samples, timed_run!(:candidate, candidate_state))
            push!(baseline_samples, timed_run!(:baseline, baseline_state))
        end
        last_baseline, last_candidate = baseline_state, candidate_state
    end
    # Readback is not timed. It is recorded so work moved out of run_candidate!
    # into candidate_factors shows up.
    started = time_ns()
    Qb, Rb = host_factors(:baseline, last_baseline)
    baseline_factors_ms = (time_ns() - started) / 1e6
    started = time_ns()
    Q, R = host_factors(:candidate, last_candidate)
    candidate_factors_ms = (time_ns() - started) / 1e6
    max_abs, relative = errors(Q, R, Qb, Rb)
    baseline_median, candidate_median = median(baseline_samples), median(candidate_samples)
    return Dict(
        "shape" => collect(shape),
        "baseline_samples_ms" => baseline_samples,
        "candidate_samples_ms" => candidate_samples,
        "baseline_median_ms" => baseline_median,
        "candidate_median_ms" => candidate_median,
        "baseline_std_ms" => length(baseline_samples) > 1 ? std(baseline_samples) : 0.0,
        "candidate_std_ms" => length(candidate_samples) > 1 ? std(candidate_samples) : 0.0,
        "baseline_factors_ms" => baseline_factors_ms,
        "candidate_factors_ms" => candidate_factors_ms,
        "speedup" => baseline_median / candidate_median,
        "correct" => matches(A, Q, R, Qb, Rb, atol, rtol),
        "max_abs_error" => max_abs,
        "relative_l2_error" => relative,
        "timer" => timer_name(),
    )
end

function environment_metadata()
    meta = Dict{String,Any}(
        "backend" => BACKEND,
        "hostname" => gethostname(),
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "device" => DEVICE === nothing ? "cpu" : string(nameof(typeof(DEVICE))),
        "timer" => timer_name(),
    )
    if on_cuda()
        meta["gpu_name"] = CUDA.name(CUDA.device())
        meta["gpu_capability"] = string(CUDA.capability(CUDA.device()))
    end
    return meta
end

function main()
    options = OPTIONS
    language = get(options, "language", "julia-$(BACKEND)")
    candidate_id = get(options, "candidate-id", "manual")
    output = get(options, "output", joinpath(ROOT, "results", "$candidate_id.json"))
    performance_shapes = parse_shapes(get(options, "shapes", "256x256,512x512,1024x1024"))
    correctness_shapes = parse_shapes(get(
        options, "correctness-shapes", "1x1,1x4,4x1,3x5,5x3,8x8,17x13",
    ))
    warmups = parse(Int, get(options, "warmups", "1"))
    repetitions = parse(Int, get(options, "repetitions", "3"))
    atol = parse(Float64, get(options, "atol", "1e-10"))
    rtol = parse(Float64, get(options, "rtol", "1e-8"))
    threads = parse(Int, get(options, "threads", "0"))
    started = time()
    evaluator_version = "householder-qr-julia-$(BACKEND)-v2"
    result = try
        get(options, "dtype", "Float64") == "Float64" || error("timed runs are Float64")
        dtypes = parse_dtypes(get(options, "correctness-dtypes", "Float32,Float64"))
        threads == 0 || Threads.nthreads() == threads ||
            error("expected $(threads) Julia threads, got $(Threads.nthreads())")
        compile_started = time()
        for dtype in dtypes
            run_both(correctness_matrix((16, 12), dtype))
        end
        compile_seconds = time() - compile_started
        correct, correctness_cases = candidate_correctness(correctness_shapes, atol, rtol, dtypes)
        workloads = correct ? [
            benchmark_workload(shape, warmups, repetitions, atol, rtol)
            for shape in performance_shapes
        ] : []
        all_correct = correct && all(workload["correct"] for workload in workloads)
        speedup = all_correct && !isempty(workloads) ?
                  exp(mean(log(workload["speedup"]) for workload in workloads)) : nothing
        Dict(
            "schema_version" => "3.0", "candidate_id" => candidate_id, "language" => language,
            "backend" => BACKEND, "evaluator_version" => evaluator_version,
            "status" => all_correct ? "passed" : "failed", "correct" => all_correct,
            "correctness_cases" => correctness_cases, "workloads" => workloads,
            "geometric_mean_speedup" => speedup, "compile_seconds" => compile_seconds,
            "end_to_end_seconds" => time() - started,
            "environment" => environment_metadata(),
            "error" => nothing, "created_at" => string(Dates.now(Dates.UTC)),
        )
    catch exception
        # A candidate exception is a scored result, not a crash: the agent
        # needs the stack, for example for a CUDA-only scalar-indexing error
        # that the CPU public test cannot reach.
        Dict(
            "schema_version" => "3.0", "candidate_id" => candidate_id, "language" => language,
            "backend" => BACKEND, "evaluator_version" => evaluator_version,
            "status" => "error", "correct" => false, "workloads" => [],
            "geometric_mean_speedup" => nothing, "compile_seconds" => nothing,
            "end_to_end_seconds" => time() - started,
            "environment" => environment_metadata(),
            "error" => sprint(showerror, exception, catch_backtrace()),
            "created_at" => string(Dates.now(Dates.UTC)),
        )
    end
    mkpath(dirname(output))
    open(output, "w") do handle
        JSON3.pretty(handle, result; allow_inf=true)
        write(handle, '\n')
    end
    println(output)
    println(result["status"], " ", candidate_id, " geomean ", something(result["geometric_mean_speedup"], "n/a"))
    result["status"] == "error" && println(result["error"])
    for row in result["workloads"]
        println(
            "  ", join(row["shape"], "x"),
            "  ", round(row["baseline_median_ms"]; digits=2), " / ",
            round(row["candidate_median_ms"]; digits=2), " ms",
            "  ", round(row["speedup"]; digits=3), "x",
            row["correct"] ? "" : "  INCORRECT",
        )
    end
    status = result["status"]
    status == "passed" && return
    exit(status == "failed" ? 2 : 1)
end

main()
