"""Shared solver infrastructure: options, results and expectation values."""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

from .._typing import ComplexArray, Matrix, RealArray
from ..core import backend as bk
from ..core.operator import Operator

__all__ = ["EOps", "Result", "Solver", "SolverOptions"]

#: Observables to record: a sequence (keys ``0, 1, ...``) or a name mapping.
EOps = Sequence[Operator] | Mapping[Any, Operator] | Operator | None

_ODE_METHODS = ("DOP853", "RK45", "RK23", "BDF", "Radau")


@dataclass(frozen=True)
class SolverOptions:
    """Numerical options common to every time-domain solver.

    Parameters
    ----------
    method:
        Integration scheme: any complex-capable :func:`scipy.integrate.solve_ivp`
        method (``"DOP853"``, ``"RK45"``, ``"RK23"``, ``"BDF"``, ``"Radau"``) or
        ``"expm"`` (Krylov action of the propagator; constant generators only).
    atol, rtol:
        Absolute and relative tolerances of the adaptive integrator.
    max_step:
        Largest allowed internal step (``inf`` for no limit).
    store_states:
        Whether :attr:`Result.states` keeps the state at every time.
    """

    method: str = "DOP853"
    atol: float = 1e-8
    rtol: float = 1e-6
    max_step: float = np.inf
    store_states: bool = False

    def __post_init__(self) -> None:
        if self.method not in (*_ODE_METHODS, "expm"):
            raise ValueError(f"unknown method {self.method!r}")
        if self.atol <= 0 or self.rtol <= 0:
            raise ValueError("tolerances must be positive")


@dataclass(frozen=True)
class Result:
    """Output of a time-domain solver.

    Attributes
    ----------
    solver:
        Name of the solver that produced the result.
    times:
        Times at which data were recorded.
    expect:
        Expectation values, keyed like the ``e_ops`` argument.
    states:
        States at every time if requested (or if no ``e_ops`` were given).
    final_state:
        State at ``times[-1]``.
    stats:
        Solver diagnostics (wall time, function evaluations, jumps...).
    """

    solver: str
    times: RealArray
    expect: dict[Hashable, np.ndarray]
    states: list[Operator] | None
    final_state: Operator | None
    stats: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        keys = list(self.expect)
        return f"Result(solver={self.solver!r}, n_times={len(self.times)}, expect={keys})"


class Solver(Protocol):
    """Interface satisfied by every time-domain solver function."""

    def __call__(
        self,
        H: Any,
        state0: Operator,
        tlist: Sequence[float] | np.ndarray,
        *args: Any,
        **kwargs: Any,
    ) -> Result: ...  # pragma: no cover - protocol


def normalize_eops(e_ops: EOps) -> dict[Hashable, Operator]:
    """Turn the accepted ``e_ops`` formats into an ordered dict."""
    if e_ops is None:
        return {}
    if isinstance(e_ops, Operator):
        return {0: e_ops}
    if isinstance(e_ops, Mapping):
        return dict(e_ops.items())
    return dict(enumerate(e_ops))


def check_tlist(tlist: Sequence[float] | np.ndarray) -> RealArray:
    """Validate a time grid: 1-D, at least one point, strictly increasing."""
    t = np.asarray(tlist, dtype=float).ravel()
    if t.size == 0:
        raise ValueError("tlist must contain at least one time")
    if t.size > 1 and np.any(np.diff(t) <= 0):
        raise ValueError("tlist must be strictly increasing")
    return t


class VectorObservables:
    r"""Pre-computed linear functionals :math:`\mathrm{tr}(O\rho)` acting on :math:`\mathrm{vec}(\rho)`."""

    def __init__(self, e_ops: Mapping[Hashable, Operator], liouville: bool) -> None:
        self.keys = list(e_ops)
        self.herm = [e_ops[k].isherm for k in self.keys]
        self.liouville = liouville
        if liouville:
            # tr(O rho) = vec(O^T) . vec(rho) with column stacking.
            rows = [bk.to_dense(e_ops[k].data).T.reshape(-1, order="F") for k in self.keys]
            self.matrix: Matrix | None = np.array(rows) if rows else None
            self.ops: list[Matrix] = []
        else:
            self.matrix = None
            self.ops = [e_ops[k].data for k in self.keys]

    def evaluate(self, y: ComplexArray) -> list[complex]:
        """Expectation values for a single state vector ``y``."""
        if self.liouville:
            if self.matrix is None:
                return []
            vals = self.matrix @ y
            return [complex(v) for v in vals]
        norm2 = float(np.vdot(y, y).real)
        return [complex(np.vdot(y, op @ y)) / norm2 for op in self.ops]

    def evaluate_many(self, ys: ComplexArray) -> dict[Hashable, np.ndarray]:
        """Expectation values for states stored as columns of ``ys``."""
        out: dict[Hashable, np.ndarray] = {}
        if not self.keys:
            return out
        if self.liouville:
            assert self.matrix is not None
            vals = self.matrix @ ys
            for i, k in enumerate(self.keys):
                out[k] = vals[i].real.copy() if self.herm[i] else vals[i].copy()
            return out
        norms = np.sum(np.abs(ys) ** 2, axis=0)
        for i, k in enumerate(self.keys):
            op = self.ops[i]
            v = np.sum(ys.conj() * (op @ ys), axis=0) / norms
            out[k] = v.real.copy() if self.herm[i] else v
        return out


def integrate(
    generator: Matrix,
    td_generators: list[tuple[Matrix, Callable[[float], complex]]],
    y0: ComplexArray,
    times: RealArray,
    options: SolverOptions,
) -> tuple[ComplexArray, dict[str, Any]]:
    r"""Integrate :math:`\dot y = \big(G_0 + \sum_k f_k(t)\,G_k\big)\,y` on ``times``.

    Returns the solution with one column per time and solver statistics.
    """
    start = time.perf_counter()
    if times.size == 1:
        return y0.reshape(-1, 1).copy(), {"nfev": 0, "method": options.method, "wall_time": 0.0}
    if options.method == "expm":
        if td_generators:
            raise ValueError("method='expm' requires a time-independent generator")
        ys = _expm_propagate(generator, y0, times)
        return ys, {"nfev": 0, "method": "expm", "wall_time": time.perf_counter() - start}

    if td_generators:

        def rhs(t: float, y: ComplexArray) -> ComplexArray:
            out = generator @ y
            for g, f in td_generators:
                out = out + complex(f(t)) * (g @ y)
            return np.asarray(out)

        extra: dict[str, Any] = {}
    else:

        def rhs(t: float, y: ComplexArray) -> ComplexArray:
            return np.asarray(generator @ y)

        extra = {"jac": generator} if options.method in ("BDF", "Radau") else {}

    sol = solve_ivp(
        rhs,
        (float(times[0]), float(times[-1])),
        y0.astype(complex),
        method=options.method,
        t_eval=times,
        atol=options.atol,
        rtol=options.rtol,
        max_step=options.max_step,
        **extra,
    )
    if not sol.success:  # pragma: no cover - defensive
        raise RuntimeError(f"integration failed: {sol.message}")
    stats = {"nfev": int(sol.nfev), "method": options.method, "wall_time": time.perf_counter() - start}
    return np.asarray(sol.y), stats


def _expm_propagate(generator: Matrix, y0: ComplexArray, times: RealArray) -> ComplexArray:
    from scipy.sparse.linalg import expm_multiply

    G = sp.csc_matrix(generator) if bk.is_sparse(generator) else generator
    dt = np.diff(times)
    if np.allclose(dt, dt[0], rtol=1e-10, atol=0.0):
        ys = expm_multiply(G, y0, start=0.0, stop=times[-1] - times[0], num=times.size, endpoint=True)
        return np.asarray(ys).T
    out = np.empty((y0.size, times.size), dtype=complex)
    out[:, 0] = y0
    for i, step in enumerate(dt, start=1):
        out[:, i] = expm_multiply(G * step, out[:, i - 1])
    return out
