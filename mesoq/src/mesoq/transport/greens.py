r"""Retarded Green's functions of open systems.

.. math::
   G^R(E) = \big[(E + i\eta) - H - \textstyle\sum_\ell \Sigma_\ell(E)\big]^{-1}
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .._typing import ComplexArray, RealArray
from .lattice import System

__all__ = ["effective_hamiltonian", "greens_function", "ldos", "rgf_greens_corner"]


def effective_hamiltonian(system: System, energy: float) -> sp.csc_matrix:
    r"""Sparse matrix :math:`E - H - \sum_\ell \Sigma_\ell(E)`."""
    n = system.n_sites
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []
    for lead in system.leads:
        s = lead.self_energy(energy)
        idx = lead.interface
        for a, ia in enumerate(idx):
            for b, ib in enumerate(idx):
                rows.append(ia)
                cols.append(ib)
                vals.append(s[a, b])
    sigma = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    return (energy * sp.identity(n, dtype=complex, format="csc") - system.H.tocsc() - sigma).tocsc()


def greens_function(
    system: System,
    energy: float,
    rows: Sequence[int] | None = None,
    cols: Sequence[int] | None = None,
) -> ComplexArray:
    r"""Block :math:`G^R_{\mathrm{rows},\,\mathrm{cols}}` (full matrix if both are ``None``).

    Only the requested columns are computed, with a single sparse LU
    factorisation.
    """
    A = effective_hamiltonian(system, energy)
    n = system.n_sites
    c = np.arange(n) if cols is None else np.asarray(cols, dtype=int)
    r = np.arange(n) if rows is None else np.asarray(rows, dtype=int)
    rhs = np.zeros((n, c.size), dtype=complex)
    rhs[c, np.arange(c.size)] = 1.0
    if n <= 400:
        X = la.solve(A.toarray(), rhs)
    else:
        X = spla.splu(A).solve(rhs)
    return np.asarray(X[r, :], dtype=complex)


def ldos(system: System, energy: float) -> RealArray:
    r"""Local density of states :math:`-\mathrm{Im}\,G^R_{ii}/\pi` on every site."""
    A = effective_hamiltonian(system, energy)
    n = system.n_sites
    if n <= 400:
        diag = np.diag(la.inv(A.toarray()))
    else:
        lu = spla.splu(A)
        diag = np.array([lu.solve(np.eye(n, 1, -i).ravel().astype(complex))[i] for i in range(n)])
    return np.asarray(-diag.imag / np.pi, dtype=float)


def rgf_greens_corner(
    slices: Sequence[ComplexArray],
    couplings: Sequence[ComplexArray],
    sigma_left: ComplexArray,
    sigma_right: ComplexArray,
    energy: float,
) -> ComplexArray:
    r"""Recursive Green's function: the block :math:`G_{N1}` of a layered system.

    Parameters
    ----------
    slices:
        Slice Hamiltonians :math:`H_1, \dots, H_N`.
    couplings:
        :math:`V_n = H_{n,n+1}` for :math:`n = 1, \dots, N-1`.
    sigma_left, sigma_right:
        Lead self-energies acting on slices 1 and N.

    Notes
    -----
    Left-connected Green's functions obey
    :math:`g_n = [E - H_n - V_{n-1}^\dagger g_{n-1} V_{n-1}]^{-1}` and
    :math:`G_{n1} = g_n V_{n-1}^\dagger G_{n-1,1}`. Cost is linear in the
    number of slices and cubic in their width.
    """
    N = len(slices)
    if len(couplings) != N - 1:
        raise ValueError("need len(couplings) == len(slices) - 1")
    m0 = slices[0].shape[0]
    z = energy * np.eye(m0)
    first = slices[0] + (sigma_left if N > 1 else sigma_left + sigma_right)
    g = la.inv(z - first)
    G_n1 = g
    for n in range(1, N):
        Vd = couplings[n - 1].conj().T
        Hn = slices[n] + (sigma_right if n == N - 1 else 0)
        m = Hn.shape[0]
        g = la.inv(energy * np.eye(m) - Hn - Vd @ g @ couplings[n - 1])
        G_n1 = g @ Vd @ G_n1
    return np.asarray(G_n1, dtype=complex)
