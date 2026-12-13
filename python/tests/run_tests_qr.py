#!/usr/bin/env python3
"""Public test for the Triton Householder QR candidate.

``run_tests_qr.py triton`` first checks that the candidate file compiles as
Python, then skips without torch, triton, and a CUDA GPU. With a GPU it checks
the candidate against the baseline in Float64 and Float32, and the baseline
against a QR factorization (A = Q R, QᵀQ = I).
"""

from __future__ import annotations

import importlib.util
import py_compile
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "qr" / "base" / "python" / "gpu" / "baseline.py"
CANDIDATE = ROOT / "qr" / "optimized" / "python" / "gpu" / "candidate.py"

SHAPES = ((1, 1), (1, 4), (4, 1), (3, 5), (5, 3), (8, 8), (17, 13))
EXTRA_SHAPES = ((6, 4), (33, 20), (20, 33), (64, 64))
ATOL, RTOL = 1e-10, 1e-8


def tolerances(dtype) -> tuple[float, float]:
    return (1e-5, 1e-5) if dtype == np.float32 else (ATOL, RTOL)


def test_matrix(shape: tuple[int, int], dtype) -> np.ndarray:
    m, n = shape
    A = np.random.default_rng(20260918 + 1000 * m + n).standard_normal((m, n))
    if (m, n) == (8, 8):
        A[:, 1] = 0.0
    return A.astype(dtype)


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def factor(module, which: str, A: np.ndarray):
    state = getattr(module, f"prepare_{which}")(np.copy(A))
    getattr(module, f"run_{which}")(state)
    return getattr(module, f"{which}_factors")(state)


def main() -> int:
    backend = sys.argv[1] if len(sys.argv) > 1 else "triton"
    if backend != "triton":
        raise SystemExit("usage: run_tests_qr.py triton")
    py_compile.compile(str(CANDIDATE), doraise=True)
    try:
        import torch
        import triton  # noqa: F401
    except ImportError:
        print("[ Info ] torch/triton not installed; Triton QR tests skipped")
        return 0
    if not torch.cuda.is_available():
        print("[ Info ] No CUDA GPU; Triton QR tests skipped")
        return 0
    baseline = load("qr_baseline", BASELINE)
    candidate = load("qr_candidate", CANDIDATE)
    for dtype in (np.float64, np.float32):
        atol, rtol = tolerances(dtype)
        for shape in (*SHAPES, *EXTRA_SHAPES):
            A = test_matrix(shape, dtype)
            m, n = shape
            label = f"{np.dtype(dtype).name} {m}x{n}"
            Qb, Rb = factor(baseline, "baseline", A)
            Q, R = factor(candidate, "candidate", A)
            # The baseline is a QR factorization.
            scale = max(np.linalg.norm(A.astype(np.float64)), 1.0)
            assert np.linalg.norm(A - Qb @ Rb) <= atol + rtol * scale, f"{label}: baseline A != Q R"
            assert np.linalg.norm(Qb.T @ Qb - np.eye(m)) <= atol + rtol * np.sqrt(m) * 10, f"{label}: baseline Q"
            # The candidate matches it.
            assert Q.dtype == dtype and R.dtype == dtype, f"{label}: dtype changed"
            assert Q.shape == (m, m) and R.shape == (m, n), f"{label}: shape"
            assert np.isfinite(Q).all() and np.isfinite(R).all(), f"{label}: not finite"
            assert not np.any(np.tril(R, -1)), f"{label}: R is not upper triangular"
            np.testing.assert_allclose(Q, Qb, atol=atol, rtol=rtol, err_msg=f"{label}: Q")
            np.testing.assert_allclose(R, Rb, atol=atol, rtol=rtol, err_msg=f"{label}: R")
        # A zero column is skipped, so R keeps an exact zero there.
        _, Rb = factor(baseline, "baseline", test_matrix((8, 8), dtype))
        assert not np.any(Rb[:, 1]), "zero column was not skipped"
    print("Triton QR candidate matches the baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
