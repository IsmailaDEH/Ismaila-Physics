r"""Standard operators: Pauli matrices, spin and bosonic ladder operators.

Conventions follow QuTiP so that results can be compared directly:
``basis(2, 0)`` is the eigenstate of :math:`\sigma_z` with eigenvalue :math:`+1`, and
:math:`\sigma_- = |1\rangle\langle 0|` lowers it to ``basis(2, 1)``. With the Hamiltonian
:math:`H = \tfrac{\omega}{2}\sigma_z`, ``basis(2, 0)`` is therefore the *excited*
state.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .operator import Operator

__all__ = [
    "charge",
    "create",
    "destroy",
    "displace",
    "jmat",
    "momentum",
    "num",
    "parity",
    "position",
    "qeye",
    "qzero",
    "sigmam",
    "sigmap",
    "sigmax",
    "sigmay",
    "sigmaz",
    "squeeze",
]


def qeye(n: int) -> Operator:
    """Identity operator on an ``n``-dimensional space."""
    return Operator(sp.identity(n, dtype=complex, format="csr"))


def qzero(n: int) -> Operator:
    """Zero operator on an ``n``-dimensional space."""
    return Operator(sp.csr_matrix((n, n), dtype=complex))


def sigmax() -> Operator:
    r"""Pauli :math:`\sigma_x`."""
    return Operator(np.array([[0, 1], [1, 0]], dtype=complex))


def sigmay() -> Operator:
    r"""Pauli :math:`\sigma_y`."""
    return Operator(np.array([[0, -1j], [1j, 0]], dtype=complex))


def sigmaz() -> Operator:
    r"""Pauli :math:`\sigma_z = \mathrm{diag}(1, -1)`."""
    return Operator(np.array([[1, 0], [0, -1]], dtype=complex))


def sigmap() -> Operator:
    r"""Raising operator :math:`\sigma_+ = |0\rangle\langle 1|`."""
    return Operator(np.array([[0, 1], [0, 0]], dtype=complex))


def sigmam() -> Operator:
    r"""Lowering operator :math:`\sigma_- = |1\rangle\langle 0|`."""
    return Operator(np.array([[0, 0], [1, 0]], dtype=complex))


def destroy(n: int, offset: int = 0) -> Operator:
    r"""Bosonic annihilation operator :math:`a` truncated to ``n`` Fock states.

    ``offset`` shifts the lowest number state (useful for displaced frames).
    """
    if n < 1:
        raise ValueError("n must be positive")
    vals = np.sqrt(np.arange(offset + 1, offset + n, dtype=float))
    return Operator(sp.diags(vals.astype(complex), 1, shape=(n, n), format="csr"))


def create(n: int, offset: int = 0) -> Operator:
    r"""Bosonic creation operator :math:`a^\dagger` truncated to ``n`` Fock states."""
    return destroy(n, offset).dag()


def num(n: int, offset: int = 0) -> Operator:
    r"""Number operator :math:`a^\dagger a`."""
    vals = np.arange(offset, offset + n, dtype=complex)
    return Operator(sp.diags(vals, 0, shape=(n, n), format="csr"))


def position(n: int) -> Operator:
    r"""Quadrature :math:`x = (a + a^\dagger)/\sqrt2`."""
    a = destroy(n)
    return (a + a.dag()) / np.sqrt(2.0)


def momentum(n: int) -> Operator:
    r"""Quadrature :math:`p = -i(a - a^\dagger)/\sqrt2`."""
    a = destroy(n)
    return -1j * (a - a.dag()) / np.sqrt(2.0)


def parity(n: int) -> Operator:
    r"""Photon-number parity :math:`P = e^{i\pi a^\dagger a}`."""
    return Operator(sp.diags((-1.0) ** np.arange(n) + 0j, 0, shape=(n, n), format="csr"))


def displace(n: int, alpha: complex) -> Operator:
    r"""Displacement operator :math:`D(\alpha) = e^{\alpha a^\dagger - \alpha^* a}` (truncated)."""
    a = destroy(n)
    return (alpha * a.dag() - np.conj(alpha) * a).to_dense().expm()


def squeeze(n: int, z: complex) -> Operator:
    r"""Single-mode squeezing :math:`S(z) = e^{(z^* a^2 - z\,a^{\dagger 2})/2}` (truncated)."""
    a = destroy(n)
    op = (np.conj(z) * (a @ a) - z * (a.dag() @ a.dag())) / 2.0
    return op.to_dense().expm()


def charge(n_max: int) -> Operator:
    r"""Charge operator :math:`\hat n = \mathrm{diag}(-n_\mathrm{max}, \dots, n_\mathrm{max})`.

    Used for superconducting circuits.
    """
    return Operator(sp.diags(np.arange(-n_max, n_max + 1, dtype=complex), 0, format="csr"))


def jmat(j: float, which: str) -> Operator:
    """Spin-``j`` angular-momentum operator ``which`` in ``{'x','y','z','+','-'}``."""
    two_j = round(2 * j)
    if two_j < 1 or abs(2 * j - two_j) > 1e-12:
        raise ValueError("j must be a positive multiple of 1/2")
    m = j - np.arange(two_j + 1)
    jp = np.zeros((two_j + 1, two_j + 1), dtype=complex)
    for k in range(1, two_j + 1):
        jp[k - 1, k] = np.sqrt(j * (j + 1) - m[k] * (m[k] + 1))
    ops = {
        "+": jp,
        "-": jp.conj().T,
        "x": (jp + jp.conj().T) / 2,
        "y": (jp - jp.conj().T) / 2j,
        "z": np.diag(m).astype(complex),
    }
    if which not in ops:
        raise ValueError("which must be one of 'x', 'y', 'z', '+', '-'")
    return Operator(ops[which])
