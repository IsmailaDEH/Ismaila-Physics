r"""Semi-infinite translationally invariant leads.

A lead is a semi-infinite stack of identical unit cells ``0, 1, 2, ...``
(cell ``0`` touches the scattering region) with

.. math::
   H_{nn} = H_0, \qquad H_{n,n+1} = V, \qquad H_{n+1,n} = V^\dagger .

The scattering-region sites listed in ``interface`` play the role of cell
``-1``: they couple to cell ``0`` through :math:`V` as well. The retarded
self-energy on the interface is :math:`\Sigma = V g_s V^\dagger`, where the
surface Green's function :math:`g_s = (E - H_0 - V g_s V^\dagger)^{-1}` is
obtained from the Bloch modes of the lead when :math:`V` is invertible
(Ando, PRB 44, 8017 (1991)), and otherwise by the Lopez Sancho-Rubio
decimation (J. Phys. F 15, 851 (1985)).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.linalg as la

from .._typing import ArrayLike, ComplexArray, RealArray

__all__ = ["Lead", "LeadModes", "chain_self_energy", "lead_modes", "surface_green_function"]


def surface_green_function(
    energy: float,
    H0: ComplexArray,
    V: ComplexArray,
    eta: float = 1e-10,
    tol: float = 1e-13,
    max_iter: int = 200,
) -> ComplexArray:
    """Retarded surface Green's function of a semi-infinite lead (decimation).

    Converges quadratically: the effective chain length doubles at each step.
    """
    m = H0.shape[0]
    z = (energy + 1j * eta) * np.eye(m)
    eps_s = H0.astype(complex).copy()
    eps = H0.astype(complex).copy()
    alpha = V.astype(complex).copy()
    beta = V.conj().T.astype(complex).copy()
    for _ in range(max_iter):
        g = la.solve(z - eps, np.eye(m))
        agb = alpha @ g @ beta
        bga = beta @ g @ alpha
        eps_s = eps_s + agb
        eps = eps + agb + bga
        alpha = alpha @ g @ alpha
        beta = beta @ g @ beta
        if np.max(np.abs(alpha)) < tol and np.max(np.abs(beta)) < tol:
            break
    else:  # pragma: no cover - only at exact band edges
        pass
    return np.asarray(la.solve(z - eps_s, np.eye(m)), dtype=complex)


@dataclass(frozen=True)
class LeadModes:
    r"""Bloch modes of a lead propagating or decaying away from the scattering region.

    Attributes
    ----------
    lambdas:
        Bloch factors :math:`\lambda = e^{ik}`, with :math:`\psi_{n+1} = \lambda\psi_n`.
    vectors:
        Mode amplitudes in one unit cell (columns).
    velocities:
        Group velocities (zero for evanescent modes).
    propagating:
        Mask of the propagating modes.
    """

    lambdas: ComplexArray
    vectors: ComplexArray
    velocities: RealArray
    propagating: np.ndarray

    @property
    def n_propagating(self) -> int:
        """Number of open channels."""
        return int(np.sum(self.propagating))


def lead_modes(energy: float, H0: ComplexArray, V: ComplexArray, tol: float = 1e-8) -> LeadModes:
    r"""Outgoing modes from the transfer matrix (requires an invertible ``V``).

    Solves :math:`V^\dagger\psi_{n-1} + (H_0 - E)\psi_n + V\psi_{n+1} = 0` with
    :math:`\psi_{n+1} = \lambda\psi_n` and keeps the ``m`` solutions that
    either decay (:math:`|\lambda| < 1`) or carry current
    :math:`v = -2\,\mathrm{Im}(\lambda\,\phi^\dagger V\phi) > 0` away from the system.
    """
    m = H0.shape[0]
    Vinv = la.inv(V)
    T = np.zeros((2 * m, 2 * m), dtype=complex)
    T[:m, :m] = Vinv @ (energy * np.eye(m) - H0)
    T[:m, m:] = -Vinv @ V.conj().T
    T[m:, :m] = np.eye(m)
    lam, vec = la.eig(T)
    phi = vec[:m, :]
    phi = phi / np.linalg.norm(phi, axis=0)
    absl = np.abs(lam)
    prop = np.abs(absl - 1) < tol
    vel = np.zeros(2 * m)
    for j in np.flatnonzero(prop):
        vel[j] = -2 * float(np.imag(lam[j] * (phi[:, j].conj() @ V @ phi[:, j])))
    keep = np.flatnonzero((~prop & (absl < 1)) | (prop & (vel > 0)))
    if keep.size != m:
        raise np.linalg.LinAlgError(f"found {keep.size} outgoing modes instead of {m}")
    return LeadModes(lam[keep], phi[:, keep], vel[keep], prop[keep])


def chain_self_energy(energy: float, t: float = 1.0, eps0: float = 0.0) -> complex:
    r"""Analytic self-energy of a semi-infinite 1-D chain coupled with hopping ``t``.

    :math:`\Sigma(E) = t^2 g_s` with
    :math:`g_s = \big(x - i\sqrt{4t^2 - x^2}\big)/(2t^2)` inside the band
    (:math:`x = E - \epsilon_0`) and the decaying branch outside.
    """
    x = energy - eps0
    t2 = t * t
    if abs(x) <= 2 * abs(t):
        g = (x - 1j * np.sqrt(4 * t2 - x * x)) / (2 * t2)
    else:
        g = (x - np.sign(x) * np.sqrt(x * x - 4 * t2)) / (2 * t2)
    return complex(t2 * g)


class Lead:
    """A semi-infinite lead attached to a set of scattering-region sites.

    Parameters
    ----------
    H0:
        Unit-cell Hamiltonian, shape ``(m, m)``.
    V:
        Hopping from cell ``n`` to cell ``n + 1`` (pointing away from the
        scattering region), shape ``(m, m)``.
    interface:
        Indices of the ``m`` scattering-region sites playing the role of cell
        ``-1`` (in the order of the unit-cell orbitals).
    eta:
        Infinitesimal broadening of the decimation.
    name:
        Optional label.
    """

    def __init__(
        self,
        H0: ArrayLike,
        V: ArrayLike,
        interface: Sequence[int],
        eta: float = 1e-10,
        name: str = "",
    ) -> None:
        self.H0: ComplexArray = np.atleast_2d(np.asarray(H0, dtype=np.complex128))
        self.V: ComplexArray = np.atleast_2d(np.asarray(V, dtype=np.complex128))
        m = self.H0.shape[0]
        if self.H0.shape != (m, m) or self.V.shape != (m, m):
            raise ValueError("H0 and V must be square matrices of equal size")
        if not np.allclose(self.H0, self.H0.conj().T):
            raise ValueError("H0 must be Hermitian")
        self.interface: list[int] = [int(i) for i in interface]
        if len(self.interface) != m:
            raise ValueError(f"interface must list {m} sites, got {len(self.interface)}")
        self.eta = float(eta)
        self.name = name
        self._cache: dict[float, ComplexArray] = {}

    def __repr__(self) -> str:
        return f"Lead(width={self.width}, interface={self.interface[:4]}{'...' if self.width > 4 else ''})"

    @property
    def width(self) -> int:
        """Number of orbitals per unit cell."""
        return int(self.H0.shape[0])

    def self_energy(self, energy: float) -> ComplexArray:
        r"""Retarded self-energy :math:`\Sigma^R(E)` on the interface sites (cached per energy)."""
        key = float(energy)
        if key not in self._cache:
            sigma: ComplexArray | None
            if self.width == 1:
                t = float(abs(self.V[0, 0]))
                sigma = np.array([[chain_self_energy(energy, t, float(self.H0[0, 0].real))]])
            else:
                sigma = self._modes_self_energy(energy)
                if sigma is None:
                    gs = surface_green_function(energy, self.H0, self.V, self.eta)
                    sigma = self.V @ gs @ self.V.conj().T
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = sigma
        return self._cache[key]

    def _modes_self_energy(self, energy: float) -> ComplexArray | None:
        r""":math:`\Sigma = VF` with :math:`F = \Phi\Lambda\Phi^{-1}`; ``None`` if not applicable."""
        if np.linalg.cond(self.V) > 1e10:
            return None
        try:
            modes = lead_modes(energy, self.H0, self.V)
            Phi = modes.vectors
            if np.linalg.cond(Phi) > 1e10:
                return None
            F = Phi @ np.diag(modes.lambdas) @ la.inv(Phi)
        except np.linalg.LinAlgError:
            return None
        return np.asarray(self.V @ F, dtype=complex)

    def modes(self, energy: float) -> LeadModes:
        """Outgoing Bloch modes at ``energy`` (requires an invertible hopping)."""
        return lead_modes(energy, self.H0, self.V)

    def gamma(self, energy: float) -> ComplexArray:
        r"""Broadening :math:`\Gamma = i(\Sigma - \Sigma^\dagger)`."""
        s = self.self_energy(energy)
        return 1j * (s - s.conj().T)

    def bands(self, k: RealArray | Sequence[float]) -> RealArray:
        r"""Band structure :math:`\mathrm{eig}[H_0 + V e^{ik} + V^\dagger e^{-ik}]`, shape ``(len(k), m)``."""
        ks = np.asarray(k, dtype=float)
        out = np.empty((ks.size, self.width))
        for i, kk in enumerate(ks):
            Hk = self.H0 + self.V * np.exp(1j * kk) + self.V.conj().T * np.exp(-1j * kk)
            out[i] = la.eigvalsh(Hk)
        return out

    def n_modes(self, energy: float, n_k: int = 4001) -> int:
        """Number of propagating channels at ``energy``.

        Uses the Bloch modes when the hopping is invertible, otherwise counts
        band crossings on a grid of ``n_k`` momenta.
        """
        if np.linalg.cond(self.V) < 1e10:
            try:
                return self.modes(energy).n_propagating
            except np.linalg.LinAlgError:  # pragma: no cover - degenerate band edge
                pass
        k = np.linspace(-np.pi, np.pi, n_k)
        e = self.bands(k) - energy
        crossings = int(np.sum(np.signbit(e[1:]) != np.signbit(e[:-1])))
        return crossings // 2
