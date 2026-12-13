"""Triton Householder QR, a translation of the supplied KernelAbstractions routine.

Reflectors are applied from the left to the augmented matrix [A | I], so the
right block finishes as Qᵀ and is transposed on the way out. As in the Julia
baselines there is one reflector per column, built with elementwise ops and
reductions on the device, and one `apply_householder` launch per column with
one program lane per active column. The reflector sends a column x to
-sign(x₁) ‖x‖ e₁. An active column whose norm is exactly zero is skipped: its
reflector is set to zero, which makes the launch a no-op.

  prepare_candidate  uploads [A | I]                     (not timed)
  run_candidate      the k loop                           (timed)
  candidate_factors  downloads B, transposes, takes triu  (not timed)

B is (m, n + m), row-major (C order), so element (i, j) is B[i * ld + j] with
ld = n + m. Nothing in `run_candidate` reads a device value on the host: the zero
test is a `torch.where`, not a Python branch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

BLOCK = 64


@triton.jit
def apply_householder(B, v, ld, ncols, k, length, BLOCK: tl.constexpr):
    j = k + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)       # one lane per active column
    mask = j < ncols
    d = tl.zeros([BLOCK], dtype=B.dtype.element_ty)
    for i in range(0, length):
        d += tl.load(v + i) * tl.load(B + (k + i) * ld + j, mask=mask, other=0.0)
    for i in range(0, length):
        cell = B + (k + i) * ld + j
        tl.store(cell, tl.load(cell, mask=mask, other=0.0) - 2 * d * tl.load(v + i), mask=mask)


def reflector(column: torch.Tensor) -> torch.Tensor:
    """Unit reflector for the active column; all zeros when the column is zero."""
    s = torch.linalg.vector_norm(column)
    nonzero = s > 0
    one = torch.ones_like(s)
    v = column / torch.where(nonzero, s, one)
    v[0] += torch.copysign(one, v[0])               # avoid cancellation
    v = v / torch.linalg.vector_norm(v)
    return torch.where(nonzero, v, torch.zeros_like(v))


@dataclass
class CandidateState:
    m: int
    n: int
    B: torch.Tensor


def prepare_candidate(A: np.ndarray) -> CandidateState:
    dtype = np.float32 if A.dtype == np.float32 else np.float64
    m, n = A.shape
    augmented = np.concatenate([np.ascontiguousarray(A, dtype=dtype), np.eye(m, dtype=dtype)], axis=1)
    B = torch.from_numpy(np.ascontiguousarray(augmented)).to("cuda")
    torch.cuda.synchronize()
    return CandidateState(m, n, B)


def run_candidate(state: CandidateState) -> CandidateState:
    B = state.B
    ld = B.shape[1]
    for k in range(min(state.m, state.n)):
        v = reflector(B[k:, k].clone())             # independent copy on the GPU
        grid = (triton.cdiv(ld - k, BLOCK),)
        apply_householder[grid](B, v, ld, ld, k, state.m - k, BLOCK=BLOCK, num_warps=2)
    torch.cuda.synchronize()
    return state


def candidate_factors(state: CandidateState) -> tuple[np.ndarray, np.ndarray]:
    result = state.B.detach().cpu().numpy()
    n = state.n
    return np.ascontiguousarray(result[:, n:].T), np.triu(result[:, :n])
