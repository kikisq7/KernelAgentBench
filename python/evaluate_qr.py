#!/usr/bin/env python3
"""Score a Triton Householder QR candidate against its baseline.

Laid out like julia/evaluate_qr.jl and cpp/evaluate_opencl_qr.cpp:
* prepare puts A on the device; run is the timed factorization; factors brings
  Q and R back. Only run is inside the timer, which is a pair of CUDA events.
* Correctness is a hard gate in Float32 and Float64 against the baseline's Q and
  R, plus exact upper-triangular R. Timed runs only happen when every
  correctness case passes. The last timed run of each size is checked again.
* Speedup is the geometric mean of baseline-median / candidate-median over the
  timed sizes.
Exit status: 0 passed, 2 failed correctness, 1 error.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import statistics
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_shapes(value: str) -> list[tuple[int, int]]:
    shapes = []
    for item in value.split(","):
        if item:
            m, n = (int(part) for part in item.split("x"))
            shapes.append((m, n))
    return shapes


def correctness_matrix(shape: tuple[int, int], dtype) -> np.ndarray:
    """Gaussian entries, the same values in both dtypes; the 8x8 case has an exact zero column."""
    m, n = shape
    A = np.random.default_rng(20260918 + 1000 * m + n).standard_normal((m, n))
    if (m, n) == (8, 8):
        A[:, 1] = 0.0
    return A.astype(dtype)


def benchmark_matrix(shape: tuple[int, int]) -> np.ndarray:
    m, n = shape
    return np.random.default_rng(7 + 1000 * m + n).standard_normal((m, n))


def judge(A, Q, R, Qb, Rb, atol: float, rtol: float) -> dict[str, Any]:
    m, n = A.shape
    Q, R, Qb, Rb = (np.asarray(x) for x in (Q, R, Qb, Rb))
    shaped = (
        Q.shape == (m, m) and R.shape == (m, n)
        and Q.dtype == A.dtype and R.dtype == A.dtype
        and Qb.shape == Q.shape and Rb.shape == R.shape
    )
    if not shaped:
        return {"correct": False, "max_abs_error": math.inf, "relative_l2_error": math.inf}
    finite = bool(np.isfinite(Q).all() and np.isfinite(R).all())
    correct = (
        finite
        and not np.any(np.tril(R, -1))
        and np.allclose(Q, Qb, atol=atol, rtol=rtol)
        and np.allclose(R, Rb, atol=atol, rtol=rtol)
    )
    if not finite:
        return {"correct": False, "max_abs_error": math.inf, "relative_l2_error": math.inf}
    Q64, R64, A64 = (x.astype(np.float64) for x in (Q, R, A))
    Qb64, Rb64 = Qb.astype(np.float64), Rb.astype(np.float64)
    tiny = np.finfo(np.float64).tiny
    return {
        "correct": bool(correct),
        "max_abs_error": float(max(np.max(np.abs(Q64 - Qb64), initial=0.0), np.max(np.abs(R64 - Rb64), initial=0.0))),
        "relative_l2_error": float(max(
            np.linalg.norm(Q64 - Qb64) / max(np.linalg.norm(Qb64), tiny),
            np.linalg.norm(R64 - Rb64) / max(np.linalg.norm(Rb64), tiny),
        )),
        "reconstruction": float(np.linalg.norm(A64 - Q64 @ R64) / max(np.linalg.norm(A64), 1.0)),
        "orthogonality": float(np.linalg.norm(Q64.T @ Q64 - np.eye(m))),
    }


class Track:
    def __init__(self, backend: str = "triton", threads: int = 0) -> None:
        self.backend = backend
        if backend == "cpu":
            if threads:
                try:
                    import numba

                    numba.set_num_threads(threads)
                except ImportError:
                    pass
            self.torch = None
            self.baseline = load_module("qr_cpu_baseline", ROOT / "qr" / "base" / "python" / "cpu" / "baseline.py")
            self.candidate = load_module("qr_cpu_candidate", ROOT / "qr" / "optimized" / "python" / "cpu" / "candidate.py")
        else:
            import torch

            self.torch = torch
            if not torch.cuda.is_available():
                raise SystemExit("CUDA is not available; the Triton evaluator needs the GPU")
            self.baseline = load_module("qr_baseline", ROOT / "qr" / "base" / "python" / "gpu" / "baseline.py")
            self.candidate = load_module("qr_candidate", ROOT / "qr" / "optimized" / "python" / "gpu" / "candidate.py")

    def functions(self, which: str):
        module = self.baseline if which == "baseline" else self.candidate
        return (
            getattr(module, f"prepare_{which}"),
            getattr(module, f"run_{which}"),
            getattr(module, f"{which}_factors"),
        )

    def factorize(self, which: str, A: np.ndarray):
        prepare, run, factors = self.functions(which)
        state = prepare(np.copy(A))
        run(state)
        if self.torch is not None:
            self.torch.cuda.synchronize()
        return factors(state)

    def timed(self, which: str, state) -> float:
        _, run, _ = self.functions(which)
        if self.backend == "cpu":
            started = time.perf_counter()
            run(state)
            return (time.perf_counter() - started) * 1e3
        torch = self.torch
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        run(state)
        stop.record()
        stop.synchronize()
        return float(start.elapsed_time(stop))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "triton"), default="triton")
    parser.add_argument("--language", default="")
    parser.add_argument("--candidate-id", default="manual")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dtype", default="Float64")
    parser.add_argument("--shapes", default="256x256,512x512,1024x1024")
    parser.add_argument("--correctness-shapes", default="1x1,1x4,4x1,3x5,5x3,8x8,17x13")
    parser.add_argument("--correctness-dtypes", default="Float32,Float64")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-8)
    # The shared argument builder passes these; QR has one step and no CPU threads.
    parser.add_argument("--correctness-steps", default="1")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    language = args.language or ("python-cpu" if args.backend == "cpu" else "python-triton")
    output = args.output or ROOT / "results" / f"{args.candidate_id}.json"
    started = time.perf_counter()
    header: dict[str, Any] = {
        "schema_version": "3.0",
        "candidate_id": args.candidate_id,
        "language": language,
        "backend": args.backend,
        "evaluator_version": f"householder-qr-python-{args.backend}-v1",
    }
    try:
        if args.dtype != "Float64":
            raise RuntimeError("timed runs are Float64")
        dtypes = []
        for name in args.correctness_dtypes.split(","):
            name = name.strip()
            if not name:
                continue
            if name not in ("Float32", "Float64"):
                raise RuntimeError(f"unknown dtype {name}")
            dtypes.append((name, np.float32 if name == "Float32" else np.float64))
        if not dtypes:
            raise RuntimeError("correctness-dtypes is empty")
        # A node whose GPU does not come up crashes the job (SystemExit below the
        # try's except Exception), leaving the trial resumable.
        track = Track(args.backend, args.threads)
        torch = track.torch

        compile_started = time.perf_counter()
        for _, dtype in dtypes:
            warm = correctness_matrix((16, 12), dtype)
            track.factorize("baseline", warm)
            track.factorize("candidate", warm)
        compile_seconds = time.perf_counter() - compile_started
        cases = []
        correct = True
        for dtype_name, dtype in dtypes:
            case_atol = 1e-5 if dtype_name == "Float32" else args.atol
            case_rtol = 1e-5 if dtype_name == "Float32" else args.rtol
            for shape in parse_shapes(args.correctness_shapes):
                A = correctness_matrix(shape, dtype)
                Qb, Rb = track.factorize("baseline", A)
                Q, R = track.factorize("candidate", A)
                result = judge(A, Q, R, Qb, Rb, case_atol, case_rtol)
                correct = correct and result["correct"]
                cases.append({
                    "dtype": dtype_name, "shape": list(shape),
                    "atol": case_atol, "rtol": case_rtol, **result,
                })
        workloads = []
        if correct:
            for shape in parse_shapes(args.shapes):
                A = benchmark_matrix(shape)
                for _ in range(args.warmups):
                    track.timed("baseline", track.functions("baseline")[0](np.copy(A)))
                    track.timed("candidate", track.functions("candidate")[0](np.copy(A)))
                baseline_samples: list[float] = []
                candidate_samples: list[float] = []
                last = {}
                for repetition in range(args.repetitions):
                    states = {
                        which: track.functions(which)[0](np.copy(A)) for which in ("baseline", "candidate")
                    }
                    order = ("baseline", "candidate") if repetition % 2 == 0 else ("candidate", "baseline")
                    for which in order:
                        elapsed = track.timed(which, states[which])
                        (baseline_samples if which == "baseline" else candidate_samples).append(elapsed)
                    last = states
                # Readback is not timed. It is recorded so work moved out of run
                # into factors shows up.
                factors_ms = {}
                factors_out = {}
                for which in ("baseline", "candidate"):
                    tick = time.perf_counter()
                    factors_out[which] = track.functions(which)[2](last[which])
                    factors_ms[which] = (time.perf_counter() - tick) * 1e3
                judged = judge(A, *factors_out["candidate"], *factors_out["baseline"], args.atol, args.rtol)
                correct = correct and judged["correct"]
                baseline_median = statistics.median(baseline_samples)
                candidate_median = statistics.median(candidate_samples)
                workloads.append({
                    "shape": list(shape),
                    "baseline_samples_ms": baseline_samples,
                    "candidate_samples_ms": candidate_samples,
                    "baseline_median_ms": baseline_median,
                    "candidate_median_ms": candidate_median,
                    "baseline_std_ms": statistics.stdev(baseline_samples) if len(baseline_samples) > 1 else 0.0,
                    "candidate_std_ms": statistics.stdev(candidate_samples) if len(candidate_samples) > 1 else 0.0,
                    "baseline_factors_ms": factors_ms["baseline"],
                    "candidate_factors_ms": factors_ms["candidate"],
                    "speedup": baseline_median / candidate_median,
                    "correct": judged["correct"],
                    "max_abs_error": judged["max_abs_error"],
                    "relative_l2_error": judged["relative_l2_error"],
                    "timer": "cpu_ns" if args.backend == "cpu" else "cuda_event",
                })
        speedup = None
        if correct and workloads:
            speedup = math.exp(sum(math.log(item["speedup"]) for item in workloads) / len(workloads))
        body = {
            **header,
            "status": "passed" if correct else "failed",
            "correct": correct,
            "correctness_cases": cases,
            "workloads": workloads,
            "geometric_mean_speedup": speedup,
            "compile_seconds": compile_seconds,
            "end_to_end_seconds": time.perf_counter() - started,
            "environment": (
                {
                    "python": platform.python_version(),
                    "backend": "cpu",
                    "cpu_threads": args.threads or None,
                }
                if args.backend == "cpu"
                else {
                    "python": platform.python_version(),
                    "backend": "triton",
                    "gpu_name": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                }
            ),
            "error": None,
            "created_at": datetime.now(UTC).isoformat(),
        }
        status = 0 if correct else 2
    except Exception:
        # A candidate exception is a scored result: the agent needs the stack,
        # for example a Triton compile error that the public test cannot reach.
        body = {
            **header,
            "status": "error",
            "correct": False,
            "workloads": [],
            "geometric_mean_speedup": None,
            "end_to_end_seconds": time.perf_counter() - started,
            "environment": {},
            "error": traceback.format_exc(),
            "created_at": datetime.now(UTC).isoformat(),
        }
        status = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(output)
    if body["status"] == "error":
        print(body["error"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
