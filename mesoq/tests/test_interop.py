"""Comparisons with QuTiP (skipped when QuTiP is not installed)."""

from __future__ import annotations

import numpy as np
import pytest

import mesoq as mq

qutip = pytest.importorskip("qutip")


@pytest.mark.interop
def test_qutip_roundtrip() -> None:
    from mesoq.interop import from_qutip, to_qutip

    op = mq.tensor(mq.sigmax(), mq.destroy(3))
    q = to_qutip(op)
    assert q.dims == [[2, 3], [2, 3]]
    assert from_qutip(q).allclose(op)
    k = from_qutip(qutip.basis(4, 2))
    assert k.isket and k.dims == ((4,), (1,))


@pytest.mark.interop
def test_mesolve_matches_qutip() -> None:
    N = 8
    a = mq.destroy(N)
    H = mq.num(N) + 0.3 * (a + a.dag())
    c = [np.sqrt(0.2) * a, np.sqrt(0.05) * mq.num(N)]
    t = np.linspace(0, 10, 51)
    ours = mq.mesolve(H, mq.coherent(N, 1.0), t, c, [mq.num(N)], mq.SolverOptions(rtol=1e-10, atol=1e-12))
    from mesoq.interop import to_qutip

    ref = qutip.mesolve(
        to_qutip(H),
        to_qutip(mq.coherent(N, 1.0)),
        t,
        [to_qutip(x) for x in c],
        e_ops=[qutip.num(N)],
        options={"atol": 1e-12, "rtol": 1e-10},
    )
    assert np.allclose(ours.expect[0], ref.expect[0], atol=1e-7)


@pytest.mark.interop
def test_wigner_and_redfield_match_qutip() -> None:
    from mesoq.interop import to_qutip

    x = np.linspace(-3, 3, 41)
    cat = mq.bosonic.cat_state(20, 1.7, -1)
    assert np.allclose(mq.wigner(cat, x, x), qutip.wigner(to_qutip(cat), x, x), atol=1e-10)
    assert np.allclose(mq.husimi_q(cat, x, x), qutip.qfunc(to_qutip(cat), x, x), atol=1e-10)
    H = mq.sigmaz() + 0.4 * mq.sigmax()
    spec = mq.noise.Ohmic(0.05, 5.0, 0.3)
    t = np.linspace(0, 20, 21)
    ours = mq.brsolve(
        H,
        mq.basis(2, 0),
        t,
        a_ops=[(mq.sigmax(), spec)],
        e_ops=[mq.sigmaz()],
        options=mq.SolverOptions(rtol=1e-10, atol=1e-12),
    )
    ref = qutip.brmesolve(
        to_qutip(H),
        qutip.basis(2, 0),
        t,
        a_ops=[[qutip.sigmax(), lambda w: float(spec(np.array(w)))]],
        e_ops=[qutip.sigmaz()],
        options={"atol": 1e-12, "rtol": 1e-10},
    )
    assert np.allclose(ours.expect[0], ref.expect[0], atol=1e-7)
