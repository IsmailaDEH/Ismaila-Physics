"""Time-domain solvers validated against analytic results."""

from __future__ import annotations

import numpy as np
import pytest

import mesoq as mq
from mesoq.dynamics.base import check_tlist, normalize_eops

from .conftest import TIGHT


def bloch_analytic_decay(t: np.ndarray, T1: float, T2: float) -> tuple[np.ndarray, np.ndarray]:
    """Free qubit starting along +x: <sx> = cos(w t) e^{-t/T2}, P_exc = ..."""
    return np.exp(-t / T2), np.exp(-t / T1)


# ------------------------------------------------------------------ helpers


def test_options_validation() -> None:
    with pytest.raises(ValueError):
        mq.SolverOptions(method="euler")
    with pytest.raises(ValueError):
        mq.SolverOptions(atol=0)


def test_tlist_and_eops_helpers() -> None:
    with pytest.raises(ValueError):
        check_tlist([])
    with pytest.raises(ValueError):
        check_tlist([0, 1, 1])
    assert list(normalize_eops(mq.sigmaz())) == [0]
    assert list(normalize_eops({"z": mq.sigmaz()})) == ["z"]
    assert normalize_eops(None) == {}


# ------------------------------------------------------------------ sesolve


def test_sesolve_rabi() -> None:
    omega = 1.3
    t = np.linspace(0, 10, 101)
    res = mq.sesolve(0.5 * omega * mq.sigmax(), mq.basis(2, 0), t, {"z": mq.sigmaz()}, TIGHT)
    assert np.allclose(res.expect["z"], np.cos(omega * t), atol=1e-7)
    assert res.states is None and res.final_state is not None
    assert "sesolve" in repr(res)
    with pytest.raises(TypeError):
        mq.sesolve(mq.sigmax(), mq.fock_dm(2, 0), t)


def test_sesolve_states_and_time_dependence() -> None:
    # resonant drive in the lab frame vs rotating-wave solution
    w0, om = 10.0, 0.4
    H = [0.5 * w0 * mq.sigmaz(), (mq.sigmax(), lambda t: om * np.cos(w0 * t))]
    t = np.linspace(0, 2 * np.pi / om, 41)
    res = mq.sesolve(H, mq.basis(2, 0), t, [mq.num(2)], mq.SolverOptions(rtol=1e-8, atol=1e-10))
    # population of basis(2, 1) ~ sin^2(om t / 2) under the RWA
    assert np.allclose(res.expect[0], np.sin(om * t / 2) ** 2, atol=0.03)
    res2 = mq.sesolve(mq.sigmax(), mq.basis(2, 0), [0.0, 1.0])
    assert res2.states is not None and len(res2.states) == 2
    single = mq.sesolve(mq.sigmax(), mq.basis(2, 0), [0.5])
    assert single.final_state is not None and single.final_state.allclose(mq.basis(2, 0))


# ------------------------------------------------------------------ mesolve


@pytest.mark.parametrize("method", ["DOP853", "RK45", "BDF", "expm"])
def test_mesolve_t1_t2(method: str) -> None:
    T1, T2, w = 5.0, 3.0, 2.0
    noise = mq.NoiseModel(T1=T1, T2=T2)
    plus = (mq.basis(2, 0) + mq.basis(2, 1)).unit()
    t = np.linspace(0, 10, 51)
    opts = mq.SolverOptions(method=method, rtol=1e-9, atol=1e-11)
    res = mq.mesolve(0.5 * w * mq.sigmaz(), plus, t, noise.collapse_ops(), [mq.sigmax(), mq.sigmaz()], opts)
    # <sx> = cos(w t) exp(-t/T2); <sz> = 1 - (1 - 0) ... relaxes from 0 to -1
    assert np.allclose(res.expect[0], np.cos(w * t) * np.exp(-t / T2), atol=1e-5)
    assert np.allclose(res.expect[1], -1 + np.exp(-t / T1), atol=1e-5)


def test_mesolve_expm_nonuniform_and_offset() -> None:
    c = [mq.sigmam()]
    t = np.array([0.5, 0.7, 1.5, 3.0])
    res = mq.mesolve(None, mq.basis(2, 0), t, c, [mq.num(2)], mq.SolverOptions(method="expm"))
    # starts at t=0.5 from the given state
    assert np.allclose(res.expect[0], 1 - np.exp(-(t - t[0])), atol=1e-10)
    tu = np.linspace(1.0, 2.0, 5)
    res = mq.mesolve(None, mq.basis(2, 0), tu, c, [mq.num(2)], mq.SolverOptions(method="expm"))
    assert np.allclose(res.expect[0], 1 - np.exp(-(tu - 1.0)), atol=1e-10)
    with pytest.raises(ValueError):
        mq.mesolve(
            [mq.sigmaz(), (mq.sigmax(), np.cos)],
            mq.basis(2, 0),
            tu,
            c,
            options=mq.SolverOptions(method="expm"),
        )


def test_mesolve_states_and_purely_time_dependent() -> None:
    t = np.linspace(0, np.pi, 11)
    H = mq.TimeDependentOperator(None, [(mq.sigmax(), lambda s: 0.5)])
    res = mq.mesolve(H, mq.basis(2, 0), t, options=TIGHT)
    assert res.states is not None
    assert res.states[-1].allclose(mq.fock_dm(2, 1), atol=1e-7)
    assert res.states[0].isherm
    res2 = mq.mesolve(
        mq.sigmax(),
        mq.basis(2, 0),
        t,
        [0.1 * mq.sigmam()],
        e_ops=[mq.destroy(2)],
        options=mq.SolverOptions(store_states=True),
    )
    assert res2.states is not None and np.iscomplexobj(res2.expect[0])


def test_mesolve_matches_sesolve_without_dissipation() -> None:
    H = 0.7 * mq.sigmax() + 0.2 * mq.sigmaz()
    t = np.linspace(0, 5, 21)
    a = mq.sesolve(H, mq.basis(2, 0), t, [mq.sigmaz()], TIGHT)
    b = mq.mesolve(H, mq.basis(2, 0), t, [], [mq.sigmaz()], TIGHT)
    assert np.allclose(a.expect[0], b.expect[0], atol=1e-7)


def test_damped_oscillator_coherent_amplitude() -> None:
    N, kappa = 20, 0.3
    a = mq.destroy(N)
    t = np.linspace(0, 5, 11)
    res = mq.mesolve(mq.num(N), mq.coherent(N, 2.0), t, [np.sqrt(kappa) * a], [a, mq.num(N)], TIGHT)
    expected = 2.0 * np.exp(-1j * t - kappa * t / 2)
    assert np.allclose(res.expect[0], expected, atol=1e-6)
    assert np.allclose(res.expect[1], 4.0 * np.exp(-kappa * t), atol=1e-6)


# ------------------------------------------------------------------ steady state


@pytest.mark.parametrize("method", ["direct", "iterative", "svd"])
def test_steadystate_driven_qubit(method: str) -> None:
    omega, gamma, delta = 1.0, 0.5, 0.3
    H = 0.5 * delta * mq.sigmaz() + 0.5 * omega * mq.sigmax()
    rho = mq.steadystate(H, [np.sqrt(gamma) * mq.sigmam()], method=method)
    s = 2 * omega**2 / (gamma**2 + 4 * delta**2)
    # population of basis(2, 0) (upper level of H) for resonance fluorescence
    assert mq.expect(mq.fock_dm(2, 0).to_dense(), rho) == pytest.approx(0.5 * s / (1 + s), abs=1e-9)


def test_steadystate_errors() -> None:
    with pytest.raises(ValueError):
        mq.steadystate(mq.sigmax(), [mq.sigmam()], method="magic")
    L = mq.liouvillian(mq.sigmax(), [mq.sigmam()])
    assert mq.steadystate(L).allclose(mq.steadystate(mq.sigmax(), [mq.sigmam()]))


# ------------------------------------------------------------------ trajectories


def test_mcsolve_converges_to_lindblad() -> None:
    H = 0.5 * mq.sigmax()
    c = [np.sqrt(0.3) * mq.sigmam()]
    t = np.linspace(0, 10, 41)
    ref = mq.mesolve(H, mq.basis(2, 0), t, c, [mq.sigmaz()], TIGHT).expect[0]
    mc = mq.mcsolve(H, mq.basis(2, 0), t, c, [mq.sigmaz()], ntraj=400, seed=7)
    sem = mc.stats["expect_sem"][0]
    assert np.all(np.abs(mc.expect[0] - ref) < 5 * sem + 1e-3)
    assert mc.stats["ntraj"] == 400
    assert any(len(j) > 0 for j in mc.stats["jumps"])


def test_mcsolve_reproducible_and_states() -> None:
    H = [0.5 * mq.sigmax(), (mq.sigmaz(), lambda s: 0.1)]
    c = [np.sqrt(0.5) * mq.sigmam()]
    t = np.linspace(0, 4, 9)
    a = mq.mcsolve(H, mq.basis(2, 0), t, c, {"x": mq.sigmap()}, ntraj=20, seed=3)
    b = mq.mcsolve(H, mq.basis(2, 0), t, c, {"x": mq.sigmap()}, ntraj=20, seed=3)
    assert np.allclose(a.expect["x"], b.expect["x"])
    assert np.iscomplexobj(a.expect["x"])
    s = mq.mcsolve(mq.sigmax(), mq.basis(2, 0), t, c, ntraj=10, seed=1)
    assert s.states is not None and s.final_state is not None
    assert s.final_state.tr() == pytest.approx(1.0)
    # no collapse operators: pure Schrödinger evolution
    p = mq.mcsolve(0.5 * mq.sigmax(), mq.basis(2, 0), [0, np.pi], [], [mq.sigmaz()], ntraj=1)
    assert p.expect[0][-1] == pytest.approx(-1.0, abs=1e-5)
    single = mq.mcsolve(mq.sigmax(), mq.basis(2, 0), [0.0], c, [mq.sigmaz()], ntraj=2)
    assert single.expect[0][0] == pytest.approx(1.0)


def test_mcsolve_errors() -> None:
    with pytest.raises(ValueError):
        mq.mcsolve(mq.sigmax(), mq.basis(2, 0), [0, 1], options=mq.SolverOptions(method="expm"))
    with pytest.raises(TypeError):
        mq.mcsolve(mq.sigmax(), mq.fock_dm(2, 0), [0, 1])
    with pytest.raises(ValueError):
        mq.mcsolve(mq.sigmax(), mq.basis(2, 0), [0, 1], ntraj=0)


# ------------------------------------------------------------------ Bloch-Redfield


def test_redfield_relaxation_rate() -> None:
    wq, gamma = 1.0, 0.2
    spec = mq.noise.Ohmic(eta=gamma / wq, omega_c=50.0, temperature=0.0)
    t = np.linspace(0, 20, 41)
    res = mq.brsolve(
        0.5 * wq * mq.sigmaz(),
        mq.basis(2, 0),
        t,
        a_ops=[(mq.sigmax(), spec)],
        e_ops=[mq.fock_dm(2, 0)],
        options=TIGHT,
    )
    g1 = float(spec(np.array([wq]))[0])
    assert np.allclose(res.expect[0], np.exp(-g1 * t), atol=1e-6)


def test_redfield_detailed_balance() -> None:
    wq, T = 1.0, 0.7
    spec = mq.noise.Ohmic(0.05, 20.0, T)
    rho = mq.brsolve(
        0.5 * wq * mq.sigmaz(), mq.basis(2, 1), [0, 400], a_ops=[(mq.sigmax(), spec)], options=TIGHT
    ).final_state
    assert rho is not None
    p_up = mq.expect(mq.fock_dm(2, 0), rho)
    assert p_up / (1 - p_up) == pytest.approx(np.exp(-wq / T), rel=1e-4)


def test_redfield_pure_dephasing_and_nonsecular() -> None:
    gamma = 0.1
    plus = (mq.basis(2, 0) + mq.basis(2, 1)).unit()
    t = np.linspace(0, 10, 11)
    res = mq.brsolve(
        0.5 * mq.sigmaz(),
        plus,
        t,
        a_ops=[(mq.sigmaz(), lambda w: gamma)],
        e_ops=[mq.sigmap()],
        options=TIGHT,
        secular=False,
    )
    # dephasing operator sigma_z with S(0) = gamma -> coherence decay rate 2 gamma
    assert np.allclose(np.abs(res.expect[0]), 0.5 * np.exp(-2 * gamma * t), atol=1e-6)
    gen, U = mq.bloch_redfield_tensor(0.5 * mq.sigmaz(), [(mq.sigmax(), lambda w: 0.1)], [mq.sigmam()])
    assert gen.shape == (4, 4) and U.isoper


def test_redfield_matches_lindblad_for_white_noise() -> None:
    gamma = 0.05
    H = 0.5 * mq.sigmaz()
    t = np.linspace(0, 30, 31)
    rb = mq.brsolve(
        H, mq.basis(2, 0), t, c_ops=[np.sqrt(gamma) * mq.sigmam()], e_ops=[mq.sigmaz()], options=TIGHT
    )
    me = mq.mesolve(H, mq.basis(2, 0), t, [np.sqrt(gamma) * mq.sigmam()], [mq.sigmaz()], TIGHT)
    assert np.allclose(rb.expect[0], me.expect[0], atol=1e-7)


# ------------------------------------------------------------------ correlations


def test_correlation_decay() -> None:
    gamma = 0.4
    taus = np.linspace(0, 5, 11)
    g = mq.correlation_2op_1t(
        0 * mq.sigmaz(), mq.basis(2, 0), taus, [np.sqrt(gamma) * mq.sigmam()], mq.sigmap(), mq.sigmam()
    )
    assert np.allclose(g, np.exp(-gamma * taus / 2), atol=1e-6)
    g_ss = mq.correlation_2op_1t(mq.sigmax(), None, taus, [mq.sigmam()], mq.sigmap(), mq.sigmam())
    assert g_ss.shape == taus.shape


def test_mollow_triplet() -> None:
    gamma, omega = 1.0, 20.0
    H = 0.5 * omega * mq.sigmax()
    w = np.linspace(-30, 30, 1201)
    S = mq.spectrum(H, w, [np.sqrt(gamma) * mq.sigmam()], mq.sigmap(), mq.sigmam())
    centre = S[np.abs(w) < 5].max()
    side = S[w > 10].max()
    w_side = w[w > 10][np.argmax(S[w > 10])]
    assert w_side == pytest.approx(omega, rel=0.02)
    assert centre / side == pytest.approx(3.0, rel=0.05)
    # total incoherent emission = <sigma+ sigma-> - |<sigma->|^2 (integral / 2 pi)
    rho = mq.steadystate(H, [np.sqrt(gamma) * mq.sigmam()])
    inc = mq.expect(mq.sigmap() @ mq.sigmam(), rho) - abs(mq.expect(mq.sigmam(), rho)) ** 2
    assert np.trapezoid(S, w) / (2 * np.pi) == pytest.approx(inc, rel=0.03)
    S_full = mq.spectrum(
        H, [0.0, 1.0], [np.sqrt(gamma) * mq.sigmam()], mq.sigmap(), mq.sigmam(), subtract_coherent=False
    )
    assert S_full.shape == (2,)
