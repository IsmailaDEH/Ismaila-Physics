r"""Phase-space quasi-probability distributions.

Phase-space points are :math:`\alpha = g(x + i y)/2`; the default
:math:`g=\sqrt2` gives :math:`x = \langle a + a^\dagger\rangle/\sqrt2` (QuTiP convention).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from .._typing import ArrayLike, RealArray
from ..core.operator import Operator, ket2dm

__all__ = ["husimi_q", "wigner", "wigner_negativity"]


def wigner(state: Operator, xvec: ArrayLike, yvec: ArrayLike, g: float = np.sqrt(2.0)) -> RealArray:
    r"""Wigner function :math:`W(x, y)` on the grid ``yvec x xvec``.

    Uses the Laguerre-polynomial recursion over Fock matrix elements, which is
    exact for the truncated state. Normalised so that
    :math:`\iint W\,dx\,dy = 1`.

    Examples
    --------
    >>> import numpy as np, mesoq as mq
    >>> x = np.linspace(-1, 1, 3)
    >>> W = mq.wigner(mq.basis(5, 0), x, x)
    >>> bool(np.isclose(W[1, 1], 1 / np.pi))
    True
    """
    rho = ket2dm(state).full()
    M = rho.shape[0]
    X, Y = np.meshgrid(np.asarray(xvec, dtype=float), np.asarray(yvec, dtype=float))
    A = 0.5 * g * (X + 1j * Y)
    A2 = 2 * A
    Wlist = [np.zeros_like(A) for _ in range(M)]
    Wlist[0] = np.exp(-2.0 * np.abs(A) ** 2) / np.pi
    W = np.real(rho[0, 0]) * np.real(Wlist[0])
    for n in range(1, M):
        Wlist[n] = (A2 * Wlist[n - 1]) / np.sqrt(n)
        W = W + 2 * np.real(rho[0, n] * Wlist[n])
    for m in range(1, M):
        temp = Wlist[m].copy()
        Wlist[m] = (np.conj(A2) * temp - np.sqrt(m) * Wlist[m - 1]) / np.sqrt(m)
        W = W + np.real(rho[m, m] * Wlist[m])
        for n in range(m + 1, M):
            temp2 = (A2 * Wlist[n - 1] - np.sqrt(m) * temp) / np.sqrt(n)
            temp = Wlist[n].copy()
            Wlist[n] = temp2
            W = W + 2 * np.real(rho[m, n] * Wlist[n])
    return np.asarray(0.5 * W * g**2, dtype=float)


def husimi_q(state: Operator, xvec: ArrayLike, yvec: ArrayLike, g: float = np.sqrt(2.0)) -> RealArray:
    r"""Husimi function :math:`Q(\alpha) = \langle\alpha|\rho|\alpha\rangle/\pi` on the grid.

    Normalised so that :math:`\iint Q\,dx\,dy = 1` (for :math:`g=\sqrt2`).
    """
    rho = ket2dm(state).full()
    M = rho.shape[0]
    X, Y = np.meshgrid(np.asarray(xvec, dtype=float), np.asarray(yvec, dtype=float))
    alpha = 0.5 * g * (X + 1j * Y)
    k = np.arange(M)[:, None, None]
    absa = np.abs(alpha)
    safe = np.where(absa > 0, absa, 1.0)
    logabs = np.where((k == 0) | (absa[None] == 0), 0.0, k * np.log(safe)[None])
    logabs = np.where((k > 0) & (absa[None] == 0), -np.inf, logabs)
    coef = np.exp(logabs - 0.5 * gammaln(k + 1) - 0.5 * np.abs(alpha)[None] ** 2) * np.exp(
        1j * k * np.angle(alpha)[None]
    )
    # <alpha|rho|alpha> = sum_mn conj(c_m) rho_mn c_n
    val = np.einsum("mxy,mn,nxy->xy", coef.conj(), rho, coef)
    # d^2 alpha = (g/2)^2 dx dy
    return np.asarray(np.real(val) / np.pi * g**2 / 4, dtype=float)


def wigner_negativity(W: ArrayLike, xvec: ArrayLike, yvec: ArrayLike) -> float:
    r"""Wigner negativity volume :math:`\tfrac12\big(\iint |W| - 1\big)` (Kenfack-Życzkowski)."""
    Warr = np.asarray(W, dtype=float)
    dx = float(np.mean(np.diff(np.asarray(xvec, dtype=float))))
    dy = float(np.mean(np.diff(np.asarray(yvec, dtype=float))))
    total = float(np.sum(Warr) * dx * dy)
    return 0.5 * (float(np.sum(np.abs(Warr)) * dx * dy) - total)
