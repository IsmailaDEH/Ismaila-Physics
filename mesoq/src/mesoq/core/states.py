"""Common quantum states."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import gammaln

from .library import displace
from .operator import Operator, ket2dm, tensor

__all__ = [
    "basis",
    "coherent",
    "coherent_dm",
    "fock",
    "fock_dm",
    "maximally_mixed_dm",
    "thermal_dm",
]


def basis(n: int | Sequence[int], k: int | Sequence[int] = 0) -> Operator:
    r"""Basis ket :math:`|k\rangle` of an ``n``-dimensional space.

    With sequences, returns the tensor product of the basis kets.

    Examples
    --------
    >>> import mesoq as mq
    >>> mq.basis([2, 3], [1, 2]).dims
    ((2, 3), (1,))
    """
    if isinstance(n, int):
        if not isinstance(k, int):
            raise TypeError("k must be an int when n is an int")
        if not 0 <= k < n:
            raise ValueError(f"basis index {k} out of range for dimension {n}")
        v = np.zeros((n, 1), dtype=complex)
        v[k, 0] = 1.0
        return Operator(v, ((n,), (1,)))
    ks = [k] * len(n) if isinstance(k, int) else list(k)
    if len(ks) != len(n):
        raise ValueError("n and k must have the same length")
    return tensor([basis(int(d), int(i)) for d, i in zip(n, ks, strict=True)])


fock = basis


def fock_dm(n: int, k: int = 0) -> Operator:
    r"""Density matrix of the number state :math:`|k\rangle`."""
    return ket2dm(basis(n, k))


def coherent(n: int, alpha: complex, method: str = "operator") -> Operator:
    r"""Coherent state :math:`|\alpha\rangle` truncated to ``n`` Fock states.

    Parameters
    ----------
    method:
        ``"operator"`` applies the truncated displacement operator to the
        vacuum (QuTiP's default); ``"analytic"`` uses the Poisson amplitudes
        :math:`e^{-|\alpha|^2/2}\,\alpha^k/\sqrt{k!}` and renormalises.
    """
    if method == "operator":
        return displace(n, alpha) @ basis(n, 0)
    if method == "analytic":
        k = np.arange(n)
        with np.errstate(divide="ignore"):
            logamp = k * np.log(abs(alpha)) if alpha != 0 else np.where(k == 0, 0.0, -np.inf)
        amp = np.exp(logamp - 0.5 * gammaln(k + 1) - abs(alpha) ** 2 / 2)
        phase = np.exp(1j * k * np.angle(alpha))
        v = (amp * phase).astype(complex)
        return Operator(v / np.linalg.norm(v), ((n,), (1,)))
    raise ValueError("method must be 'operator' or 'analytic'")


def coherent_dm(n: int, alpha: complex, method: str = "operator") -> Operator:
    """Density matrix of a coherent state."""
    return ket2dm(coherent(n, alpha, method))


def thermal_dm(n: int, n_th: float) -> Operator:
    r"""Thermal state with mean occupation :math:`n_\mathrm{th}` (truncated, renormalised)."""
    if n_th < 0:
        raise ValueError("n_th must be non-negative")
    if n_th == 0:
        return fock_dm(n, 0)
    k = np.arange(n)
    p = (n_th / (1 + n_th)) ** k
    p /= p.sum()
    return Operator(np.diag(p).astype(complex))


def maximally_mixed_dm(n: int) -> Operator:
    r"""Maximally mixed state :math:`I/n`."""
    return Operator(np.eye(n, dtype=complex) / n)
