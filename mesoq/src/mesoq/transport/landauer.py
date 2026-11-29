r"""Landauer-Büttiker transport.

The transmission from lead :math:`q` to lead :math:`p` follows the
Fisher-Lee / Caroli formula

.. math::
   T_{pq}(E) = \mathrm{Tr}\big[\Gamma_p G^R \Gamma_q G^A\big],

and the linear conductance of a spin-degenerate two-terminal device is
:math:`G = (2e^2/h)\,T`. Conductances are returned in units of
:math:`2e^2/h`; energies and temperatures share the unit of the hopping.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._typing import ArrayLike, RealArray
from .greens import greens_function, rgf_greens_corner
from .lattice import System
from .leads import Lead

__all__ = [
    "buttiker_currents",
    "conductance",
    "current",
    "fermi",
    "finite_temperature_conductance",
    "rgf_transmission",
    "transmission",
    "transmission_matrix",
]


def fermi(energy: ArrayLike, mu: float, temperature: float) -> RealArray:
    """Fermi-Dirac distribution (a step function at ``temperature = 0``)."""
    e = np.asarray(energy, dtype=float)
    if temperature == 0:
        return np.where(e < mu, 1.0, np.where(e == mu, 0.5, 0.0))
    x = np.clip((e - mu) / temperature, -700, 700)
    return 1.0 / (1.0 + np.exp(x))


def transmission(system: System, energy: float, leads: tuple[int, int] = (0, 1)) -> float:
    r"""Transmission probability :math:`T_{\mathrm{out}\leftarrow\mathrm{in}}` with ``leads = (in, out)``.

    Examples
    --------
    >>> import mesoq.transport as tr
    >>> chain = tr.systems.chain(10)
    >>> round(tr.transmission(chain, 0.5), 10)
    1.0
    """
    lin, lout = (system.leads[i] for i in leads)
    G = greens_function(system, energy, rows=lout.interface, cols=lin.interface)
    val = np.trace(lout.gamma(energy) @ G @ lin.gamma(energy) @ G.conj().T)
    return float(val.real)


def transmission_matrix(system: System, energy: float) -> RealArray:
    r"""All transmissions :math:`T_{pq}` (``[p, q]`` = from ``q`` to ``p``).

    Diagonal entries hold :math:`\mathrm{Tr}[\Gamma_p G \Gamma_p G^\dagger]`,
    which is *not* a physical transmission; :func:`buttiker_currents`
    ignores them.
    """
    nl = len(system.leads)
    all_if = [i for lead in system.leads for i in lead.interface]
    G = greens_function(system, energy, rows=all_if, cols=all_if)
    offs = np.cumsum([0] + [len(lead.interface) for lead in system.leads])
    gam = [lead.gamma(energy) for lead in system.leads]
    T = np.empty((nl, nl))
    for p in range(nl):
        for q in range(nl):
            Gpq = G[offs[p] : offs[p + 1], offs[q] : offs[q + 1]]
            T[p, q] = float(np.trace(gam[p] @ Gpq @ gam[q] @ Gpq.conj().T).real)
    return T


def conductance(system: System, energies: ArrayLike, leads: tuple[int, int] = (0, 1)) -> RealArray:
    r"""Zero-temperature conductance in units of :math:`2e^2/h` at every energy."""
    es = np.atleast_1d(np.asarray(energies, dtype=float))
    return np.array([transmission(system, float(e), leads) for e in es])


def finite_temperature_conductance(
    energies: ArrayLike, trans: ArrayLike, mu: ArrayLike, temperature: float
) -> RealArray:
    r"""Thermal smearing :math:`G(\mu) = \int dE\, T(E)\,(-\partial_E f)` of tabulated ``T(E)``."""
    e = np.asarray(energies, dtype=float)
    T = np.asarray(trans, dtype=float)
    mus = np.atleast_1d(np.asarray(mu, dtype=float))
    if temperature == 0:
        return np.interp(mus, e, T)
    out = np.empty(mus.size)
    for i, m in enumerate(mus):
        x = (e - m) / (2 * temperature)
        kernel = 1.0 / (4 * temperature * np.cosh(np.clip(x, -350, 350)) ** 2)
        out[i] = np.trapezoid(T * kernel, e)
    return out


def current(
    energies: ArrayLike,
    trans: ArrayLike,
    mu_left: float,
    mu_right: float,
    temperature: float = 0.0,
) -> float:
    r"""Landauer current :math:`I = \int dE\, T(E)[f_L(E) - f_R(E)]` in units of :math:`2e/h`."""
    e = np.asarray(energies, dtype=float)
    T = np.asarray(trans, dtype=float)
    window = fermi(e, mu_left, temperature) - fermi(e, mu_right, temperature)
    return float(np.trapezoid(T * window, e))


def buttiker_currents(T: ArrayLike, voltages: Sequence[float]) -> RealArray:
    r"""Linear-response multi-terminal currents :math:`I_p = \sum_{q\ne p} (T_{qp} V_p - T_{pq} V_q)`.

    Units: :math:`2e^2/h` times the voltage unit. Currents sum to zero.
    """
    Tm = np.array(T, dtype=float, copy=True)
    np.fill_diagonal(Tm, 0.0)
    V = np.asarray(voltages, dtype=float)
    return Tm.sum(axis=0) * V - Tm @ V


def rgf_transmission(
    slices: Sequence[np.ndarray],
    couplings: Sequence[np.ndarray],
    lead_left: Lead,
    lead_right: Lead,
    energy: float,
) -> float:
    """Transmission of a layered system with the recursive Green's function method.

    ``lead_left`` and ``lead_right`` are :class:`~mesoq.transport.Lead`
    objects whose cells match the first and last slices.
    """
    sl = lead_left.self_energy(energy)
    sr = lead_right.self_energy(energy)
    G = rgf_greens_corner(slices, couplings, sl, sr, energy)
    gl = lead_left.gamma(energy)
    gr = lead_right.gamma(energy)
    return float(np.trace(gr @ G @ gl @ G.conj().T).real)
