"""CPU Householder QR as supplied: unblocked, explicit full Q (row-major C order)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _householder_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R = np.array(A, dtype=A.dtype, order="C", copy=True)
    m, n = R.shape
    Q = np.eye(m, dtype=R.dtype)
    for k in range(min(m, n)):
        v = R[k:, k].copy()
        s = float(np.linalg.norm(v))
        if s == 0.0:
            continue
        v /= s
        v[0] += np.copysign(1.0, v[0])
        v /= np.linalg.norm(v)
        R[k:, k:] -= 2.0 * np.outer(v, v @ R[k:, k:])
        Q[:, k:] -= 2.0 * np.outer(Q[:, k:] @ v, v)
    R = np.triu(R)
    return Q, R


@dataclass
class BaselineState:
    A: np.ndarray
    Q: np.ndarray
    R: np.ndarray


def prepare_baseline(A: np.ndarray) -> BaselineState:
    M = np.ascontiguousarray(A, dtype=np.float64 if A.dtype == np.float64 else np.float32)
    m, n = M.shape
    return BaselineState(M, np.empty((m, m), dtype=M.dtype), np.empty((m, n), dtype=M.dtype))


def run_baseline(state: BaselineState) -> BaselineState:
    state.Q, state.R = _householder_qr(state.A)
    return state


def baseline_factors(state: BaselineState) -> tuple[np.ndarray, np.ndarray]:
    return state.Q, state.R