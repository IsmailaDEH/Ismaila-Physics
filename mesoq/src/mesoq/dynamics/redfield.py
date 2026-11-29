r"""Bloch-Redfield master equation for weak coupling to coloured baths.

For a system Hamiltonian :math:`H = \sum_a E_a |a\rangle\langle a|` coupled
through Hermitian operators :math:`A_k` to baths with noise spectra
:math:`S_k(\omega)`, the Redfield tensor reads (eigenbasis indices,
:math:`\omega_{ab} = E_a - E_b`)

.. math::
   R_{abcd} = \sum_k \Big[ A_{ac} A_{db}\,\tfrac12\big(S_k(\omega_{ca}) + S_k(\omega_{db})\big)
   - \tfrac12\delta_{bd}\sum_n A_{an}A_{nc}\,S_k(\omega_{cn})
   - \tfrac12\delta_{ac}\sum_n A_{dn}A_{nb}\,S_k(\omega_{dn}) \Big].

With this convention :math:`S(\omega>0)` drives relaxation: a qubit with
splitting :math:`\omega_q` and :math:`A=\sigma_x` decays at the rate
:math:`\Gamma_1 = S(\omega_q)` (and is excited at :math:`S(-\omega_q)`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .._typing import as_complex
from ..core.operator import Operator, ket2dm
from ..core.superop import SuperOperator, liouvillian
from .base import EOps, Result, SolverOptions, check_tlist, normalize_eops
from .lindblad import evolve_generator

Spectrum = Callable[[np.ndarray], np.ndarray]

__all__ = ["bloch_redfield_tensor", "brsolve"]


def _eval_spectrum(spectrum: Callable[..., object], w: np.ndarray) -> np.ndarray:
    try:
        out = np.asarray(spectrum(w), dtype=complex)
        if out.shape == w.shape:
            return out
    except (TypeError, ValueError):
        pass
    return np.vectorize(lambda x: as_complex(spectrum(float(x))))(w)


def bloch_redfield_tensor(
    H: Operator,
    a_ops: Sequence[tuple[Operator, Callable[..., object]]],
    c_ops: Sequence[Operator] = (),
    secular: bool = True,
    sec_cutoff: float = 0.1,
) -> tuple[SuperOperator, Operator]:
    r"""Bloch-Redfield generator in the eigenbasis of ``H``.

    Parameters
    ----------
    H:
        System Hamiltonian.
    a_ops:
        Pairs ``(A_k, S_k)`` of Hermitian coupling operators and noise spectra
        :math:`S_k(\omega)` (callables, vectorised or not).
    c_ops:
        Additional Lindblad collapse operators (lab frame).
    secular:
        Drop the terms that oscillate at frequencies ``|w_ab - w_cd|`` larger
        than ``sec_cutoff`` times the smallest non-zero transition frequency.

    Returns
    -------
    (SuperOperator, Operator)
        The full generator (unitary part, Redfield tensor and Lindblad terms)
        in the eigenbasis, and the unitary ``U`` whose columns are the
        eigenvectors (:math:`\rho_\mathrm{eig} = U^\dagger\rho\,U`).
    """
    evals, kets = H.eigenstates()
    U = np.column_stack([k.full().ravel() for k in kets])
    n = evals.size
    W = evals[:, None] - evals[None, :]
    T = np.zeros((n, n, n, n), dtype=complex)
    eye = np.eye(n)
    for A_op, spectrum in a_ops:
        A = U.conj().T @ A_op.full() @ U
        S = _eval_spectrum(spectrum, W)
        # term1[a,b,c,d] = A[a,c] A[d,b] (S[c,a] + S[d,b]) / 2
        T += 0.5 * np.einsum("ac,db->abcd", A, A) * (S.T[:, None, :, None] + S.T[None, :, None, :])
        M2 = np.einsum("an,nc,cn->ac", A, A, S)
        M3 = np.einsum("dn,nb,dn->db", A, A, S)
        T -= 0.5 * np.einsum("ac,bd->abcd", M2, eye)
        T -= 0.5 * np.einsum("ac,db->abcd", eye, M3)
    if secular:
        nz = np.abs(W[np.abs(W) > 1e-12])
        if nz.size:
            cutoff = sec_cutoff * nz.min()
            mask = np.abs(W[:, :, None, None] - W[None, None, :, :]) > cutoff
            T[mask] = 0.0
    # column stacking: I = a + b n  -> reshape the (b, a) ordered tensor
    R = T.transpose(1, 0, 3, 2).reshape(n * n, n * n)
    Hd = Operator(np.diag(evals).astype(complex), H.dims)
    c_eig = [Operator(U.conj().T @ c.full() @ U, c.dims) for c in c_ops]
    L = liouvillian(Hd, c_eig)
    gen = SuperOperator(L.full() + R, H.dims)
    return gen, Operator(U, H.dims)


def brsolve(
    H: Operator,
    rho0: Operator,
    tlist: Sequence[float] | np.ndarray,
    a_ops: Sequence[tuple[Operator, Callable[..., object]]] = (),
    c_ops: Sequence[Operator] = (),
    e_ops: EOps = None,
    options: SolverOptions | None = None,
    secular: bool = True,
    sec_cutoff: float = 0.1,
) -> Result:
    """Evolve a density matrix with the Bloch-Redfield master equation.

    States are returned in the original (lab) basis.

    Examples
    --------
    >>> import numpy as np, mesoq as mq
    >>> spec = mq.noise.WhiteNoise(0.1)
    >>> res = mq.brsolve(0.5 * mq.sigmaz(), mq.basis(2, 0), [0, 10],
    ...                  a_ops=[(mq.sigmax(), spec)], e_ops=[mq.num(2)])
    >>> res.expect[0].shape
    (2,)
    """
    opts = options or SolverOptions()
    times = check_tlist(tlist)
    gen, U = bloch_redfield_tensor(H, a_ops, c_ops, secular, sec_cutoff)
    u = U.full()
    rho = ket2dm(rho0)
    rho_eig = Operator(u.conj().T @ rho.full() @ u, rho.dims)
    eops = {k: Operator(u.conj().T @ o.full() @ u, o.dims) for k, o in normalize_eops(e_ops).items()}
    res = evolve_generator(gen, [], rho_eig, times, eops, opts, solver="brsolve", transform=U)
    return res
