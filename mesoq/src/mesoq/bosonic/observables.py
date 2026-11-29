"""Observables of bosonic modes."""

from __future__ import annotations

import numpy as np

from .._typing import RealArray
from ..core.library import num, parity
from ..core.operator import Operator, expect, ket2dm

__all__ = [
    "free_cat_coherence",
    "free_cat_parity",
    "mean_photon_number",
    "parity_expectation",
    "photon_distribution",
]


def mean_photon_number(state: Operator) -> float:
    r""":math:`\langle a^\dagger a\rangle`."""
    return float(np.real(expect(num(state.shape[0]), state)))


def parity_expectation(state: Operator) -> float:
    r""":math:`\langle(-1)^{a^\dagger a}\rangle`."""
    return float(np.real(expect(parity(state.shape[0]), state)))


def photon_distribution(state: Operator) -> RealArray:
    r"""Fock-state populations :math:`P(n)`."""
    return np.real(ket2dm(state).diag())


def free_cat_coherence(alpha: complex, kappa: float, t: RealArray | float) -> RealArray:
    r"""Analytic decay of the interference fringes of a cat under photon loss.

    For :math:`\dot\rho = \kappa\mathcal D[a]\rho` the coherence between
    :math:`|\alpha e^{-\kappa t/2}\rangle` and :math:`|-\alpha e^{-\kappa t/2}\rangle`
    is :math:`\exp[-2|\alpha|^2(1 - e^{-\kappa t})] \approx e^{-2\kappa|\alpha|^2 t}`.
    """
    tt = np.asarray(t, dtype=float)
    return np.exp(-2 * abs(alpha) ** 2 * (1 - np.exp(-kappa * tt)))


def free_cat_parity(alpha: complex, kappa: float, t: RealArray | float, parity: int = +1) -> RealArray:
    r"""Exact photon-number parity of a cat state decaying under :math:`\kappa\mathcal D[a]`.

    With :math:`\beta = \alpha e^{-\kappa t/2}` and fringe visibility
    :math:`c(t) =` :func:`free_cat_coherence`,

    .. math::
       \langle P\rangle(t) = \frac{e^{-2|\beta|^2} + p\,c(t)}{1 + p\,e^{-2|\alpha|^2}}

    for the initial cat :math:`(|\alpha\rangle + p|-\alpha\rangle)/\mathcal N`.
    """
    tt = np.asarray(t, dtype=float)
    beta2 = abs(alpha) ** 2 * np.exp(-kappa * tt)
    c = free_cat_coherence(alpha, kappa, tt)
    return (np.exp(-2 * beta2) + parity * c) / (1 + parity * np.exp(-2 * abs(alpha) ** 2))
