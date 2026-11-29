r"""Schrödinger-cat states and cat-qubit stabilisation schemes.

Cat states :math:`|\mathcal C_\pm\rangle \propto |\alpha\rangle \pm |-\alpha\rangle` are
eigenstates of photon-number parity. Two stabilisation schemes are provided:

* :class:`TwoPhotonDissipation` — engineered dissipation
  :math:`L_2 = \sqrt{\kappa_2}(a^2-\alpha^2)` (Mirrahimi *et al.*, NJP 2014;
  Leghtas *et al.*, Science 2015; Lescanne *et al.*, Nat. Phys. 2020);
* :class:`KerrCat` — Kerr-parametric oscillator
  :math:`H = -K a^{\dagger 2}a^2 + \epsilon_2(a^{\dagger 2} + a^2)` (Puri *et al.* 2017;
  Grimm *et al.*, Nature 2020).

Both expose the rates of the slowest Liouvillian eigenmodes: an exponentially
small **bit-flip** rate and a **phase-flip** rate close to
:math:`2\kappa_1|\alpha|^2` (each photon loss flips the parity).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.library import create, destroy, num, parity
from ..core.operator import Operator
from ..core.states import coherent
from ..core.superop import SuperOperator, liouvillian
from ..dynamics.base import EOps, Result, SolverOptions
from ..dynamics.lindblad import mesolve
from ..dynamics.stationary import steadystate

__all__ = ["CatRates", "KerrCat", "TwoPhotonDissipation", "cat_logical_basis", "cat_state"]


def cat_state(n: int, alpha: complex, parity: int = +1, method: str = "analytic") -> Operator:
    r"""Normalised cat state :math:`(|\alpha\rangle + p|-\alpha\rangle)/\mathcal N`.

    Parameters
    ----------
    n:
        Fock-space truncation.
    alpha:
        Coherent amplitude.
    parity:
        ``+1`` (even cat) or ``-1`` (odd cat).
    method:
        Passed to :func:`~mesoq.coherent`.

    Examples
    --------
    >>> import mesoq as mq
    >>> c = mq.bosonic.cat_state(20, 2.0, parity=-1)
    >>> round(mq.expect(mq.parity(20), c), 8)
    -1.0
    """
    if parity not in (1, -1):
        raise ValueError("parity must be +1 or -1")
    psi = coherent(n, alpha, method) + parity * coherent(n, -alpha, method)
    return psi.unit()


def cat_logical_basis(n: int, alpha: complex) -> dict[str, Operator]:
    r"""Logical states of the cat qubit.

    ``"+x"``/``"-x"`` are the even/odd cats; ``"+z"``/``"-z"`` are
    :math:`(|\mathcal C_+\rangle \pm |\mathcal C_-\rangle)/\sqrt2 \approx |\pm\alpha\rangle`.
    """
    cp = cat_state(n, alpha, +1)
    cm = cat_state(n, alpha, -1)
    return {
        "+x": cp,
        "-x": cm,
        "+z": ((cp + cm) / np.sqrt(2)),
        "-z": ((cp - cm) / np.sqrt(2)),
    }


@dataclass(frozen=True)
class CatRates:
    """Slowest decay rates of a stabilised cat qubit (from the Liouvillian spectrum)."""

    bit_flip: float
    phase_flip: float
    gap: float

    @property
    def bias(self) -> float:
        r"""Noise bias :math:`\Gamma_Z/\Gamma_X` (``phase_flip / bit_flip``)."""
        return self.phase_flip / self.bit_flip if self.bit_flip > 0 else np.inf


class _CatSystem:
    """Shared machinery: Liouvillian, evolution, steady state, rates."""

    N: int

    def hamiltonian(self) -> Operator:  # pragma: no cover - overridden
        raise NotImplementedError

    def collapse_ops(self) -> list[Operator]:  # pragma: no cover - overridden
        raise NotImplementedError

    @property
    def amplitude(self) -> complex:  # pragma: no cover - overridden
        raise NotImplementedError

    def liouvillian(self) -> SuperOperator:
        """Lindblad generator of the stabilised oscillator."""
        return liouvillian(self.hamiltonian(), self.collapse_ops())

    def evolve(
        self,
        rho0: Operator,
        tlist: Sequence[float] | np.ndarray,
        e_ops: EOps = None,
        options: SolverOptions | None = None,
    ) -> Result:
        """Time evolution with :func:`~mesoq.mesolve`."""
        return mesolve(self.hamiltonian(), rho0, tlist, self.collapse_ops(), e_ops, options)

    def steadystate(self) -> Operator:
        """Steady state (unique when single-photon loss is present)."""
        return steadystate(self.hamiltonian(), self.collapse_ops())

    def logical_basis(self) -> dict[str, Operator]:
        """Logical cat states for the stabilised amplitude."""
        return cat_logical_basis(self.N, self.amplitude)

    def logical_ops(self) -> dict[str, Operator]:
        r"""Logical Pauli observables :math:`X_L` (parity) and :math:`Z_L` (well sign).

        :math:`Z_L` is the restriction of
        :math:`|{+z}\rangle\langle{+z}| - |{-z}\rangle\langle{-z}|` to the code space.
        """
        b = self.logical_basis()
        return {
            "X": parity(self.N),
            "Z": b["+z"].proj() - b["-z"].proj(),
        }

    def rates(self) -> CatRates:
        r"""Bit-flip and phase-flip rates from the four slowest Liouvillian eigenvalues.

        The eigenvalues are sorted by decreasing real part: ``0`` (steady
        state), :math:`-\Gamma_X` (bit flip), :math:`-\Gamma_Z` (phase flip) and its partner, then the
        stabilisation gap. Assumes :math:`\Gamma_X < \Gamma_Z`, i.e. a cat
        large enough for the bias to be > 1.
        """
        vals = self.liouvillian().eigenvalues()
        re = -vals.real
        return CatRates(bit_flip=float(re[1]), phase_flip=float(re[2]), gap=float(re[4]))


@dataclass(frozen=True)
class TwoPhotonDissipation(_CatSystem):
    r"""Dissipatively stabilised cat qubit.

    Parameters
    ----------
    N:
        Fock truncation.
    alpha:
        Stabilised amplitude (:math:`a^2|\pm\alpha\rangle = \alpha^2|\pm\alpha\rangle`).
    kappa_2:
        Two-photon dissipation rate.
    kappa_1:
        Single-photon loss rate.
    n_th:
        Thermal occupation of the single-photon bath.
    kappa_phi:
        Pure-dephasing rate (collapse operator :math:`\sqrt{\kappa_\varphi}a^\dagger a`).
    """

    N: int
    alpha: complex
    kappa_2: float = 1.0
    kappa_1: float = 0.0
    n_th: float = 0.0
    kappa_phi: float = 0.0

    @property
    def amplitude(self) -> complex:
        return complex(self.alpha)

    def hamiltonian(self) -> Operator:
        """Zero Hamiltonian in the rotating frame of the oscillator."""
        return 0 * num(self.N)

    def collapse_ops(self) -> list[Operator]:
        a = destroy(self.N)
        ops = [np.sqrt(self.kappa_2) * (a @ a - self.alpha**2)]
        if self.kappa_1 > 0:
            ops.append(np.sqrt(self.kappa_1 * (1 + self.n_th)) * a)
            if self.n_th > 0:
                ops.append(np.sqrt(self.kappa_1 * self.n_th) * create(self.N))
        if self.kappa_phi > 0:
            ops.append(np.sqrt(self.kappa_phi) * num(self.N))
        return ops


@dataclass(frozen=True)
class KerrCat(_CatSystem):
    r"""Kerr-parametric oscillator :math:`H = -K a^{\dagger2}a^2 + \epsilon_2(a^{\dagger2} + a^2)`.

    Since :math:`H = -K(a^{\dagger2} - \alpha^{*2})(a^2 - \alpha^2) + \epsilon_2^2/K` with
    :math:`\alpha = \sqrt{\epsilon_2/K}`, both cats :math:`|\mathcal C_\pm\rangle` are
    exactly degenerate eigenstates with energy :math:`\epsilon_2^2/K`, separated
    from the rest of the spectrum by a gap :math:`\simeq 4\epsilon_2` (Puri, Boutin
    & Blais, npj Quantum Inf. 3, 18 (2017)).
    """

    N: int
    K: float
    epsilon_2: float
    kappa_1: float = 0.0
    n_th: float = 0.0
    kappa_phi: float = 0.0

    @property
    def amplitude(self) -> complex:
        return complex(np.sqrt(self.epsilon_2 / self.K))

    def hamiltonian(self) -> Operator:
        a = destroy(self.N)
        ad = a.dag()
        return -self.K * (ad @ ad @ a @ a) + self.epsilon_2 * (ad @ ad + a @ a)

    def collapse_ops(self) -> list[Operator]:
        a = destroy(self.N)
        ops: list[Operator] = []
        if self.kappa_1 > 0:
            ops.append(np.sqrt(self.kappa_1 * (1 + self.n_th)) * a)
            if self.n_th > 0:
                ops.append(np.sqrt(self.kappa_1 * self.n_th) * a.dag())
        if self.kappa_phi > 0:
            ops.append(np.sqrt(self.kappa_phi) * num(self.N))
        return ops

    def liouvillian(self) -> SuperOperator:
        if not self.collapse_ops():
            raise ValueError("KerrCat.liouvillian needs at least one dissipation channel")
        return super().liouvillian()
