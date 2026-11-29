r"""Monte-Carlo wave-function (quantum-jump) unravelling of the Lindblad equation.

Each trajectory evolves under :math:`H_\mathrm{eff} = H - \tfrac i2\sum_k c_k^\dagger c_k`
until the squared norm of the state drops below a uniform random number;
a jump :math:`\psi \to c_k\psi/\lVert c_k\psi\rVert` is then applied with
probability :math:`\propto \lVert c_k\psi\rVert^2` (Dalibard, Castin & Mølmer 1992).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from ..core import backend as bk
from ..core.operator import Operator
from ..core.timedep import HamiltonianLike, as_time_dependent
from .base import EOps, Result, SolverOptions, VectorObservables, check_tlist, normalize_eops

__all__ = ["mcsolve"]


def mcsolve(
    H: HamiltonianLike,
    psi0: Operator,
    tlist: Sequence[float] | np.ndarray,
    c_ops: Sequence[Operator] = (),
    e_ops: EOps = None,
    ntraj: int = 500,
    seed: int | None = None,
    options: SolverOptions | None = None,
) -> Result:
    """Average of ``ntraj`` quantum-jump trajectories.

    Parameters
    ----------
    H:
        Hamiltonian (possibly time dependent).
    psi0:
        Initial ket.
    tlist:
        Output times.
    c_ops:
        Collapse operators.
    e_ops:
        Observables; their trajectory average is returned in ``expect`` and
        the standard error of the mean in ``stats["expect_sem"]``.
    ntraj:
        Number of trajectories.
    seed:
        Seed of the random generator. Each trajectory receives an independent
        child stream (:class:`numpy.random.SeedSequence`), so results are
        reproducible and independent of the evaluation order.
    options:
        Integration options (``method="expm"`` is not supported).

    Returns
    -------
    Result
        ``stats["jumps"]`` lists, for each trajectory, the ``(time, channel)``
        pairs of every jump. If ``e_ops`` is empty, ``states`` holds the
        trajectory-averaged density matrices.
    """
    opts = options or SolverOptions(rtol=1e-7, atol=1e-9)
    if opts.method == "expm":
        raise ValueError("mcsolve does not support method='expm'")
    if not psi0.isket:
        raise TypeError("mcsolve requires a ket initial state")
    if ntraj < 1:
        raise ValueError("ntraj must be positive")
    times = check_tlist(tlist)
    Htd = as_time_dependent(H)
    c_list = [bk.to_sparse(c.data) for c in c_ops]
    n = psi0.shape[0]
    decay = sum((c.conj().T @ c for c in c_list), bk.to_sparse(np.zeros((n, n))))
    H0 = Htd.constant.data if Htd.constant is not None else 0 * Htd.reference.data
    G0 = bk.to_sparse(-1j * H0) - 0.5 * decay
    td = [(bk.to_sparse(-1j * op.data), f) for op, f in Htd.terms]

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        out = G0 @ y
        for g, f in td:
            out = out + complex(f(t)) * (g @ y)
        return np.asarray(out)

    eops = normalize_eops(e_ops)
    obs = VectorObservables(eops, liouville=False)
    y0 = bk.to_dense(psi0.data).ravel()
    children = np.random.SeedSequence(seed).spawn(ntraj)
    start = time.perf_counter()

    sums: dict[Any, np.ndarray] = {k: np.zeros(times.size, dtype=complex) for k in obs.keys}
    sq: dict[Any, np.ndarray] = {k: np.zeros(times.size) for k in obs.keys}
    rho_sum = np.zeros((times.size, n, n), dtype=complex) if not eops else None
    all_jumps: list[list[tuple[float, int]]] = []

    for child in children:
        rng = np.random.default_rng(child)
        ys, jumps = _trajectory(rhs, c_list, y0, times, rng, opts)
        all_jumps.append(jumps)
        if eops:
            vals = obs.evaluate_many(ys)
            for k in obs.keys:
                sums[k] += vals[k]
                sq[k] += np.abs(vals[k]) ** 2
        else:
            assert rho_sum is not None
            normed = ys / np.linalg.norm(ys, axis=0)
            rho_sum += np.einsum("it,jt->tij", normed, normed.conj())

    expect: dict[Any, np.ndarray] = {}
    sem: dict[Any, np.ndarray] = {}
    for i, k in enumerate(obs.keys):
        mean = sums[k] / ntraj
        expect[k] = mean.real if obs.herm[i] else mean
        var = np.maximum(sq[k] / ntraj - np.abs(mean) ** 2, 0.0)
        sem[k] = np.sqrt(var / max(ntraj - 1, 1))
    states = None
    final = None
    if rho_sum is not None:
        dm_dims = (psi0.dims[0], psi0.dims[0])
        states = [Operator(rho_sum[i] / ntraj, dm_dims) for i in range(times.size)]
        final = states[-1]
    stats = {
        "ntraj": ntraj,
        "jumps": all_jumps,
        "expect_sem": sem,
        "wall_time": time.perf_counter() - start,
        "method": opts.method,
    }
    return Result("mcsolve", times, expect, states, final, stats)


def _trajectory(
    rhs: Any,
    c_list: list[Any],
    y0: np.ndarray,
    times: np.ndarray,
    rng: np.random.Generator,
    opts: SolverOptions,
) -> tuple[np.ndarray, list[tuple[float, int]]]:
    """Run one trajectory; return unnormalised states (columns) and jumps."""
    out = np.empty((y0.size, times.size), dtype=complex)
    out[:, 0] = y0
    jumps: list[tuple[float, int]] = []
    if times.size == 1:
        return out, jumps
    psi = y0.astype(complex)
    t = float(times[0])
    r = rng.random()
    idx = 1

    def norm_event(_t: float, y: np.ndarray) -> float:
        return float(np.vdot(y, y).real) - r

    norm_event.terminal = True  # type: ignore[attr-defined]
    norm_event.direction = -1  # type: ignore[attr-defined]

    while idx < times.size:
        sol = solve_ivp(
            rhs,
            (t, float(times[-1])),
            psi,
            method=opts.method,
            t_eval=times[idx:],
            events=norm_event if c_list else None,
            atol=opts.atol,
            rtol=opts.rtol,
            max_step=opts.max_step,
        )
        ts = np.asarray(sol.t, dtype=float)
        m = ts.size
        if m:
            out[:, idx : idx + m] = np.asarray(sol.y).reshape(y0.size, m)
        idx += m
        if sol.status != 1:
            break
        t = float(sol.t_events[0][0])
        psi = np.asarray(sol.y_events[0][0], dtype=complex)
        candidates = [c @ psi for c in c_list]
        weights = np.array([float(np.vdot(v, v).real) for v in candidates])
        channel = int(rng.choice(len(c_list), p=weights / weights.sum()))
        psi = candidates[channel] / np.sqrt(weights[channel])
        jumps.append((t, channel))
        r = rng.random()
    return out, jumps
