r"""Closed and open-system time evolution.

* :func:`sesolve` integrates the Schrödinger equation
  :math:`\dot\psi = -i H(t)\psi`.
* :func:`mesolve` integrates the Lindblad master equation

  .. math::
     \dot\rho = -i[H(t), \rho] + \sum_k \Big(c_k\rho c_k^\dagger
     - \tfrac12\{c_k^\dagger c_k, \rho\}\Big).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .._typing import Matrix
from ..core import backend as bk
from ..core.operator import Operator, ket2dm
from ..core.superop import SuperOperator, liouvillian, operator_to_vector, spost, spre
from ..core.timedep import HamiltonianLike, as_time_dependent
from .base import (
    EOps,
    Result,
    SolverOptions,
    VectorObservables,
    check_tlist,
    integrate,
    normalize_eops,
)

__all__ = ["evolve_generator", "mesolve", "sesolve"]


def sesolve(
    H: HamiltonianLike,
    psi0: Operator,
    tlist: Sequence[float] | np.ndarray,
    e_ops: EOps = None,
    options: SolverOptions | None = None,
) -> Result:
    """Solve the Schrödinger equation for a ket.

    Parameters
    ----------
    H:
        Hamiltonian: :class:`~mesoq.Operator`, :class:`~mesoq.TimeDependentOperator`
        or list ``[H0, (H1, f1), ...]``.
    psi0:
        Initial ket.
    tlist:
        Output times (strictly increasing).
    e_ops:
        Observables to record.
    options:
        Numerical options.

    Examples
    --------
    >>> import numpy as np, mesoq as mq
    >>> res = mq.sesolve(0.5 * np.pi * mq.sigmax(), mq.basis(2, 0), [0, 1], [mq.sigmaz()])
    >>> round(float(res.expect[0][-1]), 6)
    -1.0
    """
    opts = options or SolverOptions()
    if not psi0.isket:
        raise TypeError("sesolve requires a ket initial state")
    times = check_tlist(tlist)
    Htd = as_time_dependent(H)
    G0: Matrix = (-1j * Htd.constant).data if Htd.constant is not None else 0 * Htd.reference.data
    td = [((-1j * op).data, f) for op, f in Htd.terms]
    eops = normalize_eops(e_ops)
    obs = VectorObservables(eops, liouville=False)
    y0 = bk.to_dense(psi0.data).ravel()
    ys, stats = integrate(G0, td, y0, times, opts)
    dims = psi0.dims
    store = opts.store_states or not eops
    states = [Operator(ys[:, i], dims) for i in range(times.size)] if store else None
    return Result(
        solver="sesolve",
        times=times,
        expect=obs.evaluate_many(ys),
        states=states,
        final_state=Operator(ys[:, -1], dims),
        stats=stats,
    )


def mesolve(
    H: HamiltonianLike | None,
    rho0: Operator,
    tlist: Sequence[float] | np.ndarray,
    c_ops: Sequence[Operator] = (),
    e_ops: EOps = None,
    options: SolverOptions | None = None,
) -> Result:
    r"""Solve the Lindblad master equation.

    Parameters
    ----------
    H:
        Hamiltonian (possibly time dependent) or ``None``.
    rho0:
        Initial density matrix (a ket is converted with :func:`~mesoq.ket2dm`).
    tlist:
        Output times.
    c_ops:
        Collapse operators, rates included (e.g. :math:`\sqrt{\gamma}\,a`).
    e_ops:
        Observables to record.
    options:
        Numerical options; ``method="expm"`` is available for constant ``H``.

    Examples
    --------
    >>> import numpy as np, mesoq as mq
    >>> res = mq.mesolve(None, mq.basis(2, 0), [0.0, 1.0], [mq.sigmam()], [mq.num(2)])
    >>> bool(np.isclose(res.expect[0][-1], 1 - np.exp(-1.0), atol=1e-6))
    True
    """
    opts = options or SolverOptions()
    times = check_tlist(tlist)
    rho = ket2dm(rho0)
    c_list = list(c_ops)
    td: list[tuple[Matrix, Callable[[float], complex]]] = []
    if H is None:
        L0 = liouvillian(None, c_list)
    else:
        Htd = as_time_dependent(H)
        if Htd.constant is not None or c_list:
            L0 = liouvillian(Htd.constant, c_list)
        else:
            n = rho.shape[0]
            L0 = SuperOperator(0 * bk.identity(n * n), rho.dims)
        td = [(((-1j) * (spre(op) - spost(op))).data, f) for op, f in Htd.terms]
    return evolve_generator(L0, td, rho, times, e_ops, opts, solver="mesolve")


def evolve_generator(
    L0: SuperOperator,
    td: list[tuple[Matrix, Callable[[float], complex]]],
    rho: Operator,
    times: np.ndarray,
    e_ops: EOps,
    options: SolverOptions,
    solver: str,
    transform: Operator | None = None,
) -> Result:
    r"""Integrate :math:`\frac{d}{dt}\vec\rho = \mathcal L(t)\,\vec\rho` and package a :class:`Result`.

    ``transform`` is a unitary ``U``: states are evolved in the rotated basis
    :math:`U^\dagger\rho\,U` and rotated back before being returned. Observables must
    already be expressed in the rotated basis.
    """
    eops = normalize_eops(e_ops)
    obs = VectorObservables(eops, liouville=True)
    y0 = operator_to_vector(rho)
    ys, stats = integrate(L0.data, td, y0, times, options)
    dims = rho.dims
    n = rho.shape[0]

    def _state(col: np.ndarray) -> Operator:
        m = col.reshape(n, n, order="F")
        if transform is not None:
            u = transform.full()
            m = u @ m @ u.conj().T
        return Operator(m, dims)

    store = options.store_states or not eops
    states = [_state(ys[:, i]) for i in range(times.size)] if store else None
    return Result(
        solver=solver,
        times=times,
        expect=obs.evaluate_many(ys),
        states=states,
        final_state=_state(ys[:, -1]),
        stats=stats,
    )
