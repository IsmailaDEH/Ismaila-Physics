"""Tight-binding builder for scattering regions.

Example
-------
>>> import mesoq.transport as tr
>>> b = tr.Builder()
>>> sites = [b.add_site((x, 0), onsite=0.0) for x in range(3)]
>>> b.add_hopping(sites[0], sites[1], -1.0)
>>> b.add_hopping(sites[1], sites[2], -1.0)
>>> b.attach_lead(tr.Lead([[0.0]], [[-1.0]], [sites[0]]))
0
>>> b.attach_lead(tr.Lead([[0.0]], [[-1.0]], [sites[2]]))
1
>>> sys = b.finalize()
>>> round(tr.transmission(sys, 0.3), 10)
1.0
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .._typing import RealArray
from .leads import Lead

__all__ = ["Builder", "System", "square_lattice_ribbon_lead"]


@dataclass(frozen=True)
class System:
    """Finalised scattering problem: sparse Hamiltonian plus leads.

    Attributes
    ----------
    H:
        Hamiltonian of the scattering region (CSR, Hermitian).
    leads:
        Attached leads; lead ``i`` couples to sites ``leads[i].interface``.
    positions:
        Site coordinates, shape ``(n_sites, dim)``.
    labels:
        Optional user labels of every site.
    """

    H: sp.csr_matrix
    leads: tuple[Lead, ...]
    positions: RealArray
    labels: tuple[Hashable, ...] = ()

    @property
    def n_sites(self) -> int:
        """Number of sites (orbitals) in the scattering region."""
        return int(self.H.shape[0])

    def with_onsite(self, delta: RealArray | Sequence[float]) -> System:
        """Copy with ``delta`` added to the on-site energies (e.g. disorder)."""
        d = np.asarray(delta, dtype=float)
        if d.shape != (self.n_sites,):
            raise ValueError("delta must have one entry per site")
        H = (self.H + sp.diags(d.astype(complex), format="csr")).tocsr()
        return System(H, self.leads, self.positions, self.labels)


@dataclass
class Builder:
    """Incrementally build a tight-binding scattering region.

    Sites are referenced by the integer returned by :meth:`add_site` (or by
    their label). A uniform magnetic field can be included through the
    Peierls substitution in :meth:`add_hopping`.
    """

    _onsite: list[complex] = field(default_factory=list)
    _pos: list[tuple[float, ...]] = field(default_factory=list)
    _labels: list[Hashable] = field(default_factory=list)
    _index: dict[Hashable, int] = field(default_factory=dict)
    _hops: dict[tuple[int, int], complex] = field(default_factory=dict)
    _leads: list[Lead] = field(default_factory=list)

    def add_site(self, position: Sequence[float], onsite: float = 0.0, label: Hashable | None = None) -> int:
        """Add a site and return its index."""
        idx = len(self._onsite)
        lab = tuple(position) if label is None else label
        if lab in self._index:
            raise ValueError(f"duplicate site {lab!r}")
        self._onsite.append(complex(onsite))
        self._pos.append(tuple(float(p) for p in position))
        self._labels.append(lab)
        self._index[lab] = idx
        return idx

    def site(self, label: Hashable) -> int:
        """Index of the site with ``label``."""
        return self._index[label]

    def __contains__(self, label: Hashable) -> bool:
        return label in self._index

    def set_onsite(self, i: int, value: float) -> None:
        """Overwrite the on-site energy of site ``i``."""
        self._onsite[i] = complex(value)

    def add_hopping(self, i: int, j: int, t: complex, peierls: float = 0.0) -> None:
        r"""Add the hopping :math:`H_{ij} = t` (and its Hermitian conjugate).

        Parameters
        ----------
        peierls:
            Magnetic field :math:`B` (units :math:`\hbar/(e a^2)`) in the Landau
            gauge :math:`A = (-By, 0)`: the hopping acquires the phase
            :math:`\exp[-iB\,\bar y\,(x_i - x_j)]`, :math:`\bar y = (y_i+y_j)/2`.
        """
        if i == j:
            raise ValueError("use set_onsite for diagonal terms")
        val = complex(t)
        if peierls:
            xi, yi = self._pos[i][:2]
            xj, yj = self._pos[j][:2]
            val *= np.exp(-1j * peierls * 0.5 * (yi + yj) * (xi - xj))
        self._hops[(i, j)] = val

    def attach_lead(self, lead: Lead) -> int:
        """Attach a lead; returns its index."""
        for s in lead.interface:
            if not 0 <= s < len(self._onsite):
                raise ValueError(f"interface site {s} does not exist")
        self._leads.append(lead)
        return len(self._leads) - 1

    def finalize(self) -> System:
        """Freeze the builder into a :class:`System`."""
        n = len(self._onsite)
        if n == 0:
            raise ValueError("empty system")
        rows: list[int] = []
        cols: list[int] = []
        vals: list[complex] = []
        for (i, j), t in self._hops.items():
            rows += [i, j]
            cols += [j, i]
            vals += [t, np.conj(t)]
        H = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        H = (H + sp.diags(np.asarray(self._onsite), format="csr")).tocsr()
        H.sum_duplicates()
        dim = max(len(p) for p in self._pos)
        pos = np.array([p + (0.0,) * (dim - len(p)) for p in self._pos])
        return System(H, tuple(self._leads), pos, tuple(self._labels))


def square_lattice_ribbon_lead(
    width: int,
    interface: Sequence[int],
    t: float = 1.0,
    potential: Callable[[int], float] | Sequence[float] | None = None,
    direction: int = +1,
    flux_per_plaquette: float = 0.0,
) -> Lead:
    r"""Lead made of a ribbon of the square lattice, ``width`` sites across.

    The on-site energy is :math:`4t + U(y)` so that the band bottom of the
    clean ribbon is near :math:`E = 0` (continuum limit :math:`E = t k^2`).

    Parameters
    ----------
    interface:
        System sites, ordered by transverse coordinate ``y = 0..width-1``.
    potential:
        Transverse potential ``U(y)``.
    direction:
        ``+1`` for a lead extending to ``+x`` and ``-1`` for ``-x`` (only
        matters with a magnetic field).
    flux_per_plaquette:
        Magnetic field ``B`` in the gauge of :meth:`Builder.add_hopping`.
    """
    if potential is None:
        U = np.zeros(width)
    elif callable(potential):
        U = np.array([potential(y) for y in range(width)], dtype=float)
    else:
        U = np.asarray(potential, dtype=float)
    H0 = np.diag(4 * t + U).astype(complex)
    for y in range(width - 1):
        H0[y, y + 1] = H0[y + 1, y] = -t
    # hopping from cell n to cell n+1, i.e. from x to x + direction
    phases = np.exp(-1j * flux_per_plaquette * np.arange(width) * (-direction))
    V = np.diag(-t * phases).astype(complex)
    # V maps cell n -> n+1, so H_{n, n+1} = V; with H[i,j] for i at x, j at x+dir
    return Lead(H0, V, interface)
