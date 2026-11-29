"""Steady states of Lindblad generators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..core import backend as bk
from ..core.operator import Operator
from ..core.superop import SuperOperator, liouvillian

__all__ = ["steadystate"]


def steadystate(
    H: Operator | SuperOperator | None,
    c_ops: Sequence[Operator] = (),
    method: str = "direct",
    tol: float = 1e-12,
) -> Operator:
    r"""Solve :math:`\mathcal L\rho_\mathrm{ss} = 0` with :math:`\mathrm{tr}\,\rho_\mathrm{ss} = 1`.

    Parameters
    ----------
    H:
        Hamiltonian, or directly a Liouvillian :class:`~mesoq.SuperOperator`.
    c_ops:
        Collapse operators (ignored if ``H`` is a superoperator).
    method:
        ``"direct"`` (sparse LU with one row replaced by the trace condition),
        ``"iterative"`` (LGMRES with an incomplete-LU preconditioner) or
        ``"svd"`` (dense null vector, small systems only).
    tol:
        Tolerance of the iterative solver.

    Examples
    --------
    >>> import numpy as np, mesoq as mq
    >>> rho = mq.steadystate(0.5 * mq.sigmax(), [mq.sigmam()])  # Omega = gamma = 1
    >>> round(mq.expect(mq.fock_dm(2, 0), rho), 4)  # s/2/(1+s) with s = 2
    0.3333
    """
    L = H if isinstance(H, SuperOperator) else liouvillian(H, c_ops)
    n = round(np.sqrt(L.shape[0]))
    dims = L.dims
    trace_row = np.zeros(n * n, dtype=complex)
    trace_row[np.arange(n) * (n + 1)] = 1.0

    if method == "svd":
        _, _, vh = la.svd(bk.to_dense(L.data))
        vec = vh[-1].conj()
    elif method in ("direct", "iterative"):
        A = sp.lil_matrix(bk.to_sparse(L.data))
        A[0, :] = trace_row
        A = sp.csc_matrix(A)
        b = np.zeros(n * n, dtype=complex)
        b[0] = 1.0
        if method == "direct":
            vec = spla.spsolve(A, b)
        else:
            ilu = spla.spilu(A, drop_tol=1e-6, fill_factor=20)
            M = spla.LinearOperator(A.shape, ilu.solve, dtype=complex)
            vec, info = spla.lgmres(A, b, M=M, rtol=tol, atol=0.0, maxiter=1000)
            if info != 0:  # pragma: no cover - defensive
                raise RuntimeError(f"LGMRES did not converge (info={info})")
    else:
        raise ValueError("method must be 'direct', 'iterative' or 'svd'")

    rho = np.asarray(vec).reshape(n, n, order="F")
    rho = 0.5 * (rho + rho.conj().T)
    rho /= np.trace(rho)
    return Operator(rho, dims)
