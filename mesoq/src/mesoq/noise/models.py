r"""Phenomenological noise models (T1, T2, thermal occupation) as collapse operators.

For a lowering operator :math:`a` (``sigmam`` for a qubit, ``destroy`` for a
mode) the model produces

.. math::
   c_1 = \sqrt{\Gamma_1 (n_\mathrm{th}+1)}\,a,\quad
   c_2 = \sqrt{\Gamma_1 n_\mathrm{th}}\,a^\dagger,\quad
   c_3 = \sqrt{2\Gamma_\varphi}\,a^\dagger a,

with :math:`\Gamma_1 = 1/T_1` and :math:`\Gamma_\varphi = 1/T_2 - 1/(2T_1)`. For a
qubit, :math:`c_3 = \sqrt{2\Gamma_\varphi}\,\sigma_+\sigma_-` is equivalent to
:math:`\sqrt{\Gamma_\varphi/2}\,\sigma_z`, so that coherences decay as
:math:`e^{-t/T_2}` at zero temperature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.library import destroy, sigmam
from ..core.operator import Operator

__all__ = ["NoiseModel"]


@dataclass(frozen=True)
class NoiseModel:
    r"""Markovian relaxation and dephasing specified by :math:`T_1`, :math:`T_2` and :math:`n_\mathrm{th}`.

    Parameters
    ----------
    T1:
        Energy relaxation time (``inf`` for none).
    T2:
        Coherence time; defaults to the relaxation limit :math:`T_2 = 2T_1`.
    n_th:
        Thermal occupation of the bath at the transition frequency.

    Examples
    --------
    >>> import mesoq as mq
    >>> len(mq.NoiseModel(T1=10.0, T2=5.0).collapse_ops())
    2
    """

    T1: float = np.inf
    T2: float | None = None
    n_th: float = 0.0

    def __post_init__(self) -> None:
        if self.T1 <= 0:
            raise ValueError("T1 must be positive")
        if self.T2 is not None and (self.T2 <= 0 or self.T2 > 2 * self.T1 * (1 + 1e-12)):
            raise ValueError("T2 must satisfy 0 < T2 <= 2 T1")
        if self.n_th < 0:
            raise ValueError("n_th must be non-negative")

    @property
    def gamma1(self) -> float:
        r"""Relaxation rate :math:`\Gamma_1 = 1/T_1`."""
        return 0.0 if np.isinf(self.T1) else 1.0 / self.T1

    @property
    def gamma_phi(self) -> float:
        r"""Pure-dephasing rate :math:`\Gamma_\varphi = 1/T_2 - 1/(2T_1)`."""
        if self.T2 is None:
            return 0.0
        return max(1.0 / self.T2 - 0.5 * self.gamma1, 0.0)

    @property
    def Tphi(self) -> float:
        r"""Pure-dephasing time :math:`T_\varphi = 1/\Gamma_\varphi`."""
        g = self.gamma_phi
        return np.inf if g == 0 else 1.0 / g

    def collapse_ops(self, lowering: Operator | int = 2) -> list[Operator]:
        """Collapse operators for the given lowering operator.

        Parameters
        ----------
        lowering:
            Lowering operator, or an integer dimension: ``2`` gives
            :func:`~mesoq.sigmam`, ``N > 2`` gives :func:`~mesoq.destroy`.
        """
        if isinstance(lowering, int):
            a = sigmam() if lowering == 2 else destroy(lowering)
        else:
            a = lowering
        ops: list[Operator] = []
        g1 = self.gamma1
        if g1 > 0:
            ops.append(np.sqrt(g1 * (self.n_th + 1)) * a)
            if self.n_th > 0:
                ops.append(np.sqrt(g1 * self.n_th) * a.dag())
        if self.gamma_phi > 0:
            ops.append(np.sqrt(2 * self.gamma_phi) * (a.dag() @ a))
        return ops
