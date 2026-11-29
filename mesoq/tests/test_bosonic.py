"""Cat states, cat-qubit stabilisation and phase-space functions."""

from __future__ import annotations

import numpy as np
import pytest

import mesoq as mq
from mesoq import bosonic

N = 30


def test_cat_states_parity_and_logical_basis() -> None:
    for p in (+1, -1):
        c = bosonic.cat_state(N, 2.0, parity=p)
        assert c.norm() == pytest.approx(1.0)
        assert bosonic.parity_expectation(c) == pytest.approx(p, abs=1e-10)
    with pytest.raises(ValueError):
        bosonic.cat_state(N, 2.0, parity=0)
    basis = bosonic.cat_logical_basis(N, 2.0)
    assert abs(basis["+z"].overlap(mq.coherent(N, 2.0, "analytic"))) == pytest.approx(1.0, abs=1e-3)
    assert abs(basis["+x"].overlap(basis["-x"])) < 1e-12
    assert bosonic.mean_photon_number(mq.coherent(N, 1.5)) == pytest.approx(2.25, abs=1e-8)
    P = bosonic.photon_distribution(mq.coherent(N, 1.0))
    assert P.sum() == pytest.approx(1.0) and P[0] == pytest.approx(np.exp(-1.0), rel=1e-6)


def test_wigner_known_values() -> None:
    x = np.linspace(-4, 4, 81)
    W0 = mq.wigner(mq.basis(10, 0), x, x)
    dx = x[1] - x[0]
    assert np.sum(W0) * dx * dx == pytest.approx(1.0, abs=1e-4)
    W1 = mq.wigner(mq.basis(10, 1), x, x)
    assert W1[40, 40] == pytest.approx(-1 / np.pi)
    Wc = mq.wigner(mq.coherent(20, 1.0 + 1.0j), x, x)
    j, i = np.unravel_index(np.argmax(Wc), Wc.shape)
    assert x[i] == pytest.approx(np.sqrt(2), abs=0.1) and x[j] == pytest.approx(np.sqrt(2), abs=0.1)
    odd = bosonic.cat_state(N, 2.0, parity=-1)
    Wodd = mq.wigner(odd, x, x)
    assert Wodd[40, 40] == pytest.approx(-1 / np.pi, abs=1e-8)  # W(0) = parity / pi
    assert bosonic.wigner_negativity(Wodd, x, x) > 0.1
    assert bosonic.wigner_negativity(W0, x, x) == pytest.approx(0.0, abs=1e-6)


def test_husimi_q() -> None:
    x = np.linspace(-6, 6, 121)
    Q = mq.husimi_q(mq.coherent(25, 1.0), x, x)
    dx = x[1] - x[0]
    assert np.sum(Q) * dx * dx == pytest.approx(1.0, abs=1e-3)
    assert np.all(Q >= -1e-14)
    Q0 = mq.husimi_q(mq.fock_dm(5, 0), [0.0], [0.0])
    assert Q0[0, 0] == pytest.approx(1 / (2 * np.pi))


def test_free_cat_decoherence_formula() -> None:
    alpha, kappa = 2.0, 0.1
    t = np.array([0.0, 0.5, 1.0, 2.0])
    cat = bosonic.cat_state(N, alpha, +1)
    res = mq.mesolve(
        None,
        cat,
        t,
        [np.sqrt(kappa) * mq.destroy(N)],
        [mq.parity(N)],
        mq.SolverOptions(rtol=1e-9, atol=1e-11),
    )
    assert np.allclose(res.expect[0], bosonic.free_cat_parity(alpha, kappa, t), atol=1e-6)
    # for large alpha the parity equals the fringe visibility exp(-2|a|^2 (1 - e^{-kt}))
    assert np.allclose(res.expect[0], bosonic.free_cat_coherence(alpha, kappa, t), atol=2e-3)
    odd = mq.mesolve(
        None,
        bosonic.cat_state(N, 1.0, -1),
        t,
        [np.sqrt(kappa) * mq.destroy(N)],
        [mq.parity(N)],
        mq.SolverOptions(rtol=1e-9, atol=1e-11),
    )
    assert np.allclose(odd.expect[0], bosonic.free_cat_parity(1.0, kappa, t, parity=-1), atol=1e-6)


def test_two_photon_dissipation_rates() -> None:
    k1 = 0.01
    rates = [bosonic.TwoPhotonDissipation(N=24, alpha=a, kappa_2=1.0, kappa_1=k1).rates() for a in (1.2, 1.8)]
    for a, r in zip((1.2, 1.8), rates, strict=True):
        assert r.phase_flip == pytest.approx(2 * k1 * a**2, rel=0.06)
        assert r.gap > r.phase_flip
    assert rates[1].bit_flip < 1e-2 * rates[0].bit_flip  # exponential suppression
    assert rates[1].bias > rates[0].bias > 1
    assert bosonic.CatRates(0.0, 1.0, 2.0).bias == np.inf


def test_two_photon_dissipation_evolution_and_steady_state() -> None:
    sys_ = bosonic.TwoPhotonDissipation(N=20, alpha=1.5, kappa_2=1.0, kappa_1=0.02, n_th=0.01, kappa_phi=0.01)
    assert len(sys_.collapse_ops()) == 4
    res = sys_.evolve(mq.basis(20, 0), np.linspace(0, 6, 7), [mq.num(20)])
    assert res.expect[0][-1] == pytest.approx(1.5**2, rel=0.05)
    ss = sys_.steadystate()
    assert ss.tr() == pytest.approx(1.0)
    ops = sys_.logical_ops()
    assert mq.expect(ops["Z"], sys_.logical_basis()["+z"]) == pytest.approx(1.0, abs=1e-6)
    assert sys_.hamiltonian().full().sum() == 0


def test_kerr_cat() -> None:
    kc = bosonic.KerrCat(N=30, K=1.0, epsilon_2=2.25, kappa_1=0.02, n_th=0.01, kappa_phi=0.005)
    assert kc.amplitude == pytest.approx(1.5)
    # both cats are degenerate eigenstates with energy eps2^2 / K
    H = kc.hamiltonian()
    for p in (+1, -1):
        cat = bosonic.cat_state(30, kc.amplitude, p)
        residual = (H @ cat - (2.25**2) * cat).norm()
        assert residual < 1e-5
    assert len(kc.collapse_ops()) == 3
    r = kc.rates()
    assert r.phase_flip > r.bit_flip
    with pytest.raises(ValueError):
        bosonic.KerrCat(N=10, K=1.0, epsilon_2=1.0).liouvillian()
