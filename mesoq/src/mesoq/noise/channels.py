r"""Quantum channels in Kraus form, :math:`\rho \mapsto \sum_k K_k\rho K_k^\dagger`."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.operator import Operator, ket2dm
from ..core.superop import SuperOperator, sprepost

__all__ = [
    "amplitude_damping",
    "apply_kraus",
    "choi_matrix",
    "depolarizing",
    "is_cptp",
    "kraus_to_super",
    "phase_damping",
    "thermal_relaxation",
]


def _check_prob(p: float, name: str) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")


def amplitude_damping(gamma: float) -> list[Operator]:
    r"""Amplitude damping :math:`|0\rangle \to |1\rangle` with probability :math:`\gamma`.

    Uses the QuTiP basis convention.
    """
    _check_prob(gamma, "gamma")
    k0 = np.array([[np.sqrt(1 - gamma), 0], [0, 1]], dtype=complex)
    k1 = np.array([[0, 0], [np.sqrt(gamma), 0]], dtype=complex)
    return [Operator(k0), Operator(k1)]


def phase_damping(lam: float) -> list[Operator]:
    r"""Phase damping: coherences are multiplied by :math:`\sqrt{1-\lambda}`."""
    _check_prob(lam, "lam")
    k0 = np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex)
    k1 = np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)
    return [Operator(k0), Operator(k1)]


def depolarizing(p: float) -> list[Operator]:
    r"""Depolarising channel :math:`\rho \mapsto (1-p)\,\rho + p\,I/2`."""
    _check_prob(p, "p")
    paulis = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.array([[1, 0], [0, -1]]),
    ]
    weights = [1 - 3 * p / 4, p / 4, p / 4, p / 4]
    return [Operator(np.sqrt(w) * m) for w, m in zip(weights, paulis, strict=True)]


def thermal_relaxation(t: float, T1: float, T2: float, n_th: float = 0.0) -> list[Operator]:
    r"""Kraus operators of the qubit T1/T2 channel after time ``t``.

    Populations relax towards the thermal state with probability
    :math:`1 - e^{-t/T_1}` and coherences decay as :math:`e^{-t/T_2}`.
    Requires :math:`T_2 \le 2T_1`.
    """
    if t < 0 or T1 <= 0 or T2 <= 0 or T2 > 2 * T1 * (1 + 1e-12):
        raise ValueError("need t >= 0, T1 > 0 and 0 < T2 <= 2 T1")
    p_exc = n_th / (2 * n_th + 1)  # equilibrium population of |0> (excited)
    g = 1 - np.exp(-t / T1)
    # generalized amplitude damping
    a0 = np.sqrt(1 - p_exc)
    a1 = np.sqrt(p_exc)
    kraus = [
        a0 * np.array([[np.sqrt(1 - g), 0], [0, 1]]),
        a0 * np.array([[0, 0], [np.sqrt(g), 0]]),
        a1 * np.array([[1, 0], [0, np.sqrt(1 - g)]]),
        a1 * np.array([[0, np.sqrt(g)], [0, 0]]),
    ]
    # extra pure dephasing so that the total coherence decay is exp(-t/T2)
    target = np.exp(-t / T2)
    current = np.sqrt(1 - g)
    lam = 1 - (target / current) ** 2 if current > 0 else 0.0
    lam = float(np.clip(lam, 0.0, 1.0))
    out: list[Operator] = []
    for k in kraus:
        for d in phase_damping(lam):
            out.append(d @ Operator(k.astype(complex)))
    return [k for k in out if np.linalg.norm(k.full()) > 1e-15]


def apply_kraus(rho: Operator, kraus: Sequence[Operator]) -> Operator:
    """Apply a channel to a density matrix (or ket)."""
    r = ket2dm(rho)
    out = 0 * r
    for k in kraus:
        out = out + k @ r @ k.dag()
    return out


def kraus_to_super(kraus: Sequence[Operator]) -> SuperOperator:
    """Superoperator (column stacking) of a Kraus channel."""
    total: SuperOperator | int = 0
    for k in kraus:
        total = total + sprepost(k, k.dag())
    assert isinstance(total, SuperOperator)
    return total


def choi_matrix(kraus: Sequence[Operator]) -> Operator:
    r"""Choi matrix :math:`\sum_{ij} |i\rangle\langle j| \otimes \mathcal E(|i\rangle\langle j|)`."""
    d = kraus[0].shape[1]
    blocks = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            e = np.zeros((d, d), dtype=complex)
            e[i, j] = 1.0
            img = sum(k.full() @ e @ k.full().conj().T for k in kraus)
            blocks[i * d : (i + 1) * d, j * d : (j + 1) * d] = img
    return Operator(blocks, ((d, d), (d, d)))


def is_cptp(kraus: Sequence[Operator], atol: float = 1e-10) -> bool:
    """Check trace preservation and complete positivity (Choi matrix PSD)."""
    d = kraus[0].shape[1]
    s = sum(k.dag().full() @ k.full() for k in kraus)
    if not np.allclose(s, np.eye(d), atol=atol):
        return False
    evals = np.linalg.eigvalsh(choi_matrix(kraus).full())
    return bool(evals.min() >= -atol)
