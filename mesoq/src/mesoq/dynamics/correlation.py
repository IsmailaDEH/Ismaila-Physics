r"""Two-time correlation functions and emission spectra (quantum regression theorem).

For a Lindblad generator :math:`\mathcal L` and :math:`\tau \ge 0`,

.. math::
   \langle A(t+\tau) B(t)\rangle = \mathrm{tr}\big[A\, e^{\mathcal L\tau}(B\rho(t))\big].
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .._typing import ComplexArray, RealArray
from ..core import backend as bk
from ..core.operator import Operator, expect, ket2dm
from ..core.superop import liouvillian, operator_to_vector
from .base import SolverOptions, check_tlist, integrate
from .stationary import steadystate

__all__ = ["correlation_2op_1t", "spectrum"]


def correlation_2op_1t(
    H: Operator,
    rho0: Operator | None,
    taulist: Sequence[float] | np.ndarray,
    c_ops: Sequence[Operator],
    a_op: Operator,
    b_op: Operator,
    options: SolverOptions | None = None,
) -> ComplexArray:
    r"""Correlation :math:`\langle A(\tau) B(0)\rangle` for :math:`\tau` in ``taulist``.

    Parameters
    ----------
    rho0:
        State at :math:`\tau = 0`; ``None`` uses the steady state.
    """
    opts = options or SolverOptions(rtol=1e-8, atol=1e-10)
    taus = check_tlist(taulist)
    L = liouvillian(H, c_ops)
    rho = steadystate(L) if rho0 is None else ket2dm(rho0)
    x0 = operator_to_vector(b_op @ rho)
    ys, _ = integrate(L.data, [], x0, taus, opts)
    row = bk.to_dense(a_op.data).T.reshape(-1, order="F")
    return np.asarray(row @ ys)


def spectrum(
    H: Operator,
    wlist: Sequence[float] | np.ndarray,
    c_ops: Sequence[Operator],
    a_op: Operator,
    b_op: Operator,
    subtract_coherent: bool = True,
) -> RealArray:
    r"""Stationary emission spectrum by direct linear solves in Liouville space.

    .. math::
       S(\omega) = \int_{-\infty}^{\infty} d\tau\, e^{-i\omega\tau}
       \langle A(\tau) B(0)\rangle_\mathrm{ss}
       = -2\,\mathrm{Re}\,\mathrm{tr}\big[A\,(\mathcal L - i\omega)^{-1} B\rho_\mathrm{ss}\big],

    valid for :math:`B = A^\dagger`. With ``subtract_coherent=True`` the elastic
    part is removed by using the fluctuations :math:`A - \langle A\rangle` and
    :math:`B - \langle B\rangle`. The stationary mode is projected out of
    :math:`\mathcal L` (rank-one shift), so the solve is regular at
    :math:`\omega = 0` and the elastic delta peak is never included.

    Examples
    --------
    >>> import numpy as np, mesoq as mq
    >>> w = np.linspace(-5, 5, 5)
    >>> S = mq.spectrum(mq.sigmax(), w, [mq.sigmam()], mq.sigmap(), mq.sigmam())
    >>> S.shape
    (5,)
    """
    L = liouvillian(H, c_ops)
    rho = steadystate(L)
    a, b = a_op, b_op
    if subtract_coherent:
        a = a - expect(a_op, rho)
        b = b - expect(b_op, rho)
    n2 = L.shape[0]
    n = rho.shape[0]
    diag_idx = np.arange(n) * (n + 1)
    vec_ss = operator_to_vector(rho)
    rows = np.repeat(np.arange(n2), n)
    cols = np.tile(diag_idx, n2)
    shift = sp.csc_matrix((np.repeat(vec_ss, n), (rows, cols)), shape=(n2, n2))
    Ls = sp.csc_matrix(bk.to_sparse(L.data)) - shift
    x = operator_to_vector(b @ rho)
    row = bk.to_dense(a.data).T.reshape(-1, order="F")
    eye = sp.identity(n2, dtype=complex, format="csc")
    out = np.empty(len(wlist))
    for i, w in enumerate(np.asarray(wlist, dtype=float)):
        y = spla.spsolve(Ls - 1j * w * eye, x)
        out[i] = -2.0 * float(np.real(row @ y))
    return out
