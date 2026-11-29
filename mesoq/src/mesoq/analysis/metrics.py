"""Distances, purities and entanglement measures."""

from __future__ import annotations

import numpy as np
import scipy.linalg as la

from ..core.operator import Operator, ket2dm

__all__ = ["concurrence", "entropy_vn", "fidelity", "purity", "trace_distance"]


def _psd_sqrt(m: np.ndarray) -> np.ndarray:
    vals, vecs = la.eigh(0.5 * (m + m.conj().T))
    return (vecs * np.sqrt(np.clip(vals, 0, None))) @ vecs.conj().T


def fidelity(a: Operator, b: Operator) -> float:
    r"""Uhlmann fidelity :math:`F = \mathrm{tr}\sqrt{\sqrt\rho\,\sigma\sqrt\rho}` (not squared).

    For two kets this reduces to :math:`|\langle a|b\rangle|`.
    """
    if a.isket and b.isket:
        return float(abs(a.overlap(b)))
    ra = ket2dm(a).full()
    rb = ket2dm(b).full()
    s = _psd_sqrt(ra)
    inner = s @ rb @ s
    vals = la.eigvalsh(0.5 * (inner + inner.conj().T))
    return float(np.sum(np.sqrt(np.clip(vals, 0, None))))


def trace_distance(a: Operator, b: Operator) -> float:
    r"""Trace distance :math:`\tfrac12\lVert\rho - \sigma\rVert_1`."""
    d = ket2dm(a).full() - ket2dm(b).full()
    return float(0.5 * np.sum(np.abs(la.eigvalsh(0.5 * (d + d.conj().T)))))


def purity(rho: Operator) -> float:
    r""":math:`\mathrm{tr}\,\rho^2`."""
    r = ket2dm(rho).full()
    return float(np.real(np.vdot(r, r)))


def entropy_vn(rho: Operator, base: float = np.e) -> float:
    r"""Von Neumann entropy :math:`-\mathrm{tr}\,\rho\ln\rho` (``base=2`` for bits)."""
    vals = la.eigvalsh(ket2dm(rho).full())
    vals = vals[vals > 1e-15]
    return float(-np.sum(vals * np.log(vals)) / np.log(base))


def concurrence(rho: Operator) -> float:
    """Wootters concurrence of a two-qubit state."""
    r = ket2dm(rho).full()
    if r.shape != (4, 4):
        raise ValueError("concurrence is defined for two-qubit states")
    sy = np.array([[0, -1j], [1j, 0]])
    yy = np.kron(sy, sy)
    rt = yy @ r.conj() @ yy
    vals = np.sqrt(np.clip(np.sort(np.real(la.eigvals(r @ rt)))[::-1], 0, None))
    return float(max(0.0, vals[0] - vals[1] - vals[2] - vals[3]))
