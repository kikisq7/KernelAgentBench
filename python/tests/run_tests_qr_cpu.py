#!/usr/bin/env python3
"""Public correctness test for the CPU Householder QR candidate."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "qr" / "base" / "python" / "cpu" / "baseline.py"
CANDIDATE = ROOT / "qr" / "optimized" / "python" / "cpu" / "candidate.py"

SHAPES = ((1, 1), (1, 4), (4, 1), (3, 5), (5, 3), (8, 8), (17, 13))
EXTRA_SHAPES = ((6, 4), (33, 20), (20, 33), (64, 64))
ATOL, RTOL = 1e-10, 1e-8


def tolerances(dtype) -> tuple[float, float]:
    return (1e-5, 1e-5) if dtype == np.float32 else (ATOL, RTOL)


def test_matrix(shape: tuple[int, int], dtype) -> np.ndarray:
    m, n = shape
    A = np.random.default_rng(20260918 + 1000 * m + n).standard_normal((m, n))
    if shape == (8, 8):
        A[:, 1] = 0.0
    return A.astype(dtype)


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def factor(module, which: str, A: np.ndarray):
    state = getattr(module, f"prepare_{which}")(np.copy(A))
    getattr(module, f"run_{which}")(state)
    return getattr(module, f"{which}_factors")(state)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] not in ("cpu",):
        raise SystemExit("usage: run_tests_qr_cpu.py [cpu]")
    baseline = load("qr_cpu_baseline", BASELINE)
    candidate = load("qr_cpu_candidate", CANDIDATE)
    for dtype in (np.float64, np.float32):
        atol, rtol = tolerances(dtype)
        for shape in (*SHAPES, *EXTRA_SHAPES):
            A = test_matrix(shape, dtype)
            label = f"{np.dtype(dtype).name} {shape[0]}x{shape[1]}"
            Qb, Rb = factor(baseline, "baseline", A)
            Q, R = factor(candidate, "candidate", A)
            scale = max(float(np.linalg.norm(A.astype(np.float64))), 1.0)
            assert np.linalg.norm(A - Qb @ Rb) <= atol + rtol * scale, f"{label}: baseline"
            m = shape[0]
            assert np.linalg.norm(Qb.T @ Qb - np.eye(m)) <= atol + rtol * np.sqrt(m) * 10
            assert Q.dtype == dtype and R.dtype == dtype
            assert not np.any(np.tril(R, -1))
            np.testing.assert_allclose(Q, Qb, atol=atol, rtol=rtol, err_msg=f"{label}: Q")
            np.testing.assert_allclose(R, Rb, atol=atol, rtol=rtol, err_msg=f"{label}: R")
        _, Rb = factor(baseline, "baseline", test_matrix((8, 8), dtype))
        assert not np.any(Rb[:, 1]), "zero column was not skipped"
    print("CPU Householder QR candidate matches the baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())