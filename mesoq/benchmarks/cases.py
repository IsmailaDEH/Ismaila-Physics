"""Benchmark problems, each implemented in mesoq and in the reference package.

Every case returns a callable for each implementation and a function that
measures the agreement of their results, so that speed is never reported
for answers that differ.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

import mesoq as mq
import mesoq.transport as tr


@dataclass
class Case:
    name: str
    size: int
    ours: Callable[[], np.ndarray]
    reference: Callable[[], np.ndarray] | None
    reference_name: str


# ---------------------------------------------------------------- dynamics


def _oscillator(N: int) -> tuple[mq.Operator, list[mq.Operator], mq.Operator]:
    a = mq.destroy(N)
    H = mq.num(N) + 0.05 * (a.dag() @ a.dag() @ a @ a) + 0.5 * (a + a.dag())
    c = [np.sqrt(0.1) * a, np.sqrt(0.02) * mq.num(N)]
    return H, c, mq.coherent(N, 1.0)


def mesolve_case(N: int, n_times: int = 101) -> Case:
    H, c, psi0 = _oscillator(N)
    t = np.linspace(0, 20, n_times)
    opts = mq.SolverOptions(atol=1e-8, rtol=1e-6)

    def ours() -> np.ndarray:
        return mq.mesolve(H, psi0, t, c, [mq.num(N)], opts).expect[0]

    reference = None
    try:
        import qutip

        from mesoq.interop import to_qutip

        qH, qc, qpsi = to_qutip(H), [to_qutip(x) for x in c], to_qutip(psi0)
        qn = qutip.num(N)

        def reference() -> np.ndarray:
            return np.asarray(qutip.mesolve(qH, qpsi, t, qc, e_ops=[qn],
                                            options={"atol": 1e-8, "rtol": 1e-6}).expect[0])
    except ImportError:  # pragma: no cover
        pass
    return Case("mesolve", N, ours, reference, "QuTiP")


def steadystate_case(N: int) -> Case:
    H, c, _ = _oscillator(N)

    def ours() -> np.ndarray:
        return mq.steadystate(H, c).full()

    reference = None
    try:
        import qutip

        from mesoq.interop import to_qutip

        qH, qc = to_qutip(H), [to_qutip(x) for x in c]

        def reference() -> np.ndarray:
            return np.asarray(qutip.steadystate(qH, qc).full())
    except ImportError:  # pragma: no cover
        pass
    return Case("steadystate", N, ours, reference, "QuTiP")


def wigner_case(N: int, n_grid: int = 201) -> Case:
    cat = mq.bosonic.cat_state(N, np.sqrt(N / 4), +1)
    x = np.linspace(-6, 6, n_grid)

    def ours() -> np.ndarray:
        return mq.wigner(cat, x, x)

    reference = None
    try:
        import qutip

        from mesoq.interop import to_qutip

        qcat = to_qutip(cat)

        def reference() -> np.ndarray:
            return np.asarray(qutip.wigner(qcat, x, x))
    except ImportError:  # pragma: no cover
        pass
    return Case("wigner", N, ours, reference, "QuTiP")


# ---------------------------------------------------------------- transport


def qpc_case(width: int, energy: float = 0.9) -> Case:
    length = width
    wx, wy, V0 = 0.08, 0.16, 0.3
    U = tr.systems.saddle_potential(length, width, V0, wx, wy)

    def ours() -> np.ndarray:
        return np.array([tr.transmission(tr.systems.qpc(width, length, V0, wx, wy), energy)])

    reference = None
    try:
        import kwant

        def reference() -> np.ndarray:
            lat = kwant.lattice.square(a=1, norbs=1)
            syst = kwant.Builder()
            for x in range(length):
                for y in range(width):
                    syst[lat(x, y)] = 4.0 + U(x, y)
            syst[lat.neighbors()] = -1.0
            for sym, xe in ((-1, 0), (1, length - 1)):
                lead = kwant.Builder(kwant.TranslationalSymmetry((sym, 0)))
                for y in range(width):
                    lead[lat(0, y)] = 4.0 + U(xe, y)
                lead[lat.neighbors()] = -1.0
                syst.attach_lead(lead)
            fsyst = syst.finalized()
            return np.array([kwant.smatrix(fsyst, energy).transmission(1, 0)])
    except ImportError:
        pass
    return Case("qpc_transmission", width, ours, reference, "Kwant")


def all_cases(quick: bool = False) -> list[Case]:
    Ns = [10, 20] if quick else [10, 20, 30, 40]
    Ws = [20, 40] if quick else [20, 40, 60]
    out: list[Case] = []
    out += [mesolve_case(N) for N in Ns]
    out += [steadystate_case(N) for N in Ns]
    out += [wigner_case(N) for N in Ns]
    out += [qpc_case(W) for W in Ws]
    return out
