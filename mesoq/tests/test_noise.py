"""Noise spectra, filter functions, stochastic processes, models and channels."""

from __future__ import annotations

import numpy as np
import pytest

import mesoq as mq
from mesoq import noise

from .conftest import random_dm

# ------------------------------------------------------------------ spectra


def test_spectra_values_and_validation() -> None:
    w = np.array([-2.0, 0.0, 2.0])
    assert np.allclose(noise.WhiteNoise(0.3)(w), 0.3)
    lor = noise.Lorentzian(2.0, 0.5)
    assert lor(0.0) == pytest.approx(2.0)
    assert np.allclose(lor(w), lor(-w))
    oh0 = noise.Ohmic(0.1, 10.0)
    assert oh0(-1.0) == 0.0 and oh0(1.0) == pytest.approx(0.1 * np.exp(-0.1))
    ohT = noise.Ohmic(0.1, 10.0, temperature=0.5)
    assert ohT(0.0) == pytest.approx(0.05)
    assert ohT(-1.0) / ohT(1.0) == pytest.approx(np.exp(-2.0))
    f = noise.OneOverF(1.0, omega_ir=0.1, omega_uv=10.0)
    assert f(1.0) == pytest.approx(1.0) and f(0.01) == pytest.approx(10.0) and f(20.0) == 0.0
    total = noise.WhiteNoise(1.0) + lor + noise.WhiteNoise(2.0)
    assert isinstance(total, noise.SumSpectrum) and len(total.parts) == 3
    assert total(0.0) == pytest.approx(5.0)
    assert "WhiteNoise" in repr(total) and "Lorentzian" in repr(lor) and "Ohmic" in repr(ohT)
    assert "OneOverF" in repr(f)
    assert noise.WhiteNoise(1.0).__add__(3) is NotImplemented
    for bad in (
        lambda: noise.WhiteNoise(-1),
        lambda: noise.Lorentzian(1, 0),
        lambda: noise.Ohmic(1, 0),
        lambda: noise.OneOverF(1, 1, 0.5),
    ):
        with pytest.raises(ValueError):
            bad()


def test_filter_function_limits() -> None:
    t = 2.0
    w = np.array([0.0, 1e-3, 1.0, 5.0])
    ramsey = noise.filter_function(w, t)
    assert ramsey[0] == pytest.approx(t**2)
    assert np.allclose(ramsey[2:], 4 * np.sin(w[2:] * t / 2) ** 2 / w[2:] ** 2)
    echo = noise.filter_function(w, t, n_pulses=1)
    assert echo[0] == pytest.approx(0.0)
    assert np.allclose(echo[2:], 16 * np.sin(w[2:] * t / 4) ** 4 / w[2:] ** 2)
    custom = noise.filter_function(w, t, pulse_fractions=[0.5])
    assert np.allclose(custom, echo)
    with pytest.raises(ValueError):
        noise.filter_function(w, t, pulse_fractions=[1.2])
    with pytest.raises(ValueError):
        noise.filter_function(w, t, n_pulses=-1)


def test_dephasing_exponent_white_and_quasistatic() -> None:
    t = np.array([0.0, 0.5, 1.0, 2.0])
    chi = noise.dephasing_exponent(noise.WhiteNoise(0.4), t)
    assert np.allclose(chi, 0.2 * t, rtol=2e-3, atol=1e-6)
    chi_e = noise.dephasing_exponent(noise.WhiteNoise(0.4), t, n_pulses=1)
    assert np.allclose(chi_e, 0.2 * t, rtol=2e-3, atol=1e-6)
    # quasi-static Gaussian noise (tau_c >> t): chi = sigma^2 t^2 / 2
    sigma = 0.3
    slow = noise.Lorentzian(sigma**2, 1e4)
    tt = np.array([1.0, 3.0])
    assert np.allclose(noise.dephasing_exponent(slow, tt), sigma**2 * tt**2 / 2, rtol=2e-3)
    # echo refocuses quasi-static noise
    assert np.all(noise.dephasing_exponent(slow, tt, n_pulses=1) < 1e-3 * sigma**2 * tt**2)
    coh = noise.coherence_decay(noise.WhiteNoise(0.4), [1.0])
    assert coh[0] == pytest.approx(np.exp(-0.2), rel=1e-3)


def test_one_over_f_echo_beats_ramsey() -> None:
    spec = noise.OneOverF(1e-2, omega_ir=1e-3, omega_uv=1e3)
    t = np.array([5.0, 10.0])
    chi_r = noise.dephasing_exponent(spec, t)
    chi_e = noise.dephasing_exponent(spec, t, n_pulses=1)
    chi_c = noise.dephasing_exponent(spec, t, n_pulses=4)
    assert np.all(chi_e < chi_r) and np.all(chi_c < chi_e)


# ------------------------------------------------------------------ stochastic


def test_ou_statistics(rng: np.random.Generator) -> None:
    ou = noise.OrnsteinUhlenbeck(sigma=0.5, tau_c=2.0)
    t = np.linspace(0, 40, 401)
    x = ou.sample(t, 400, rng)
    assert x.shape == (400, 401)
    assert np.var(x) == pytest.approx(0.25, rel=0.1)
    lag = 20  # 2.0 time units = tau_c
    corr = np.mean(x[:, :-lag] * x[:, lag:])
    assert corr == pytest.approx(0.25 * np.exp(-1.0), rel=0.15)
    assert isinstance(ou.spectrum(), noise.Lorentzian)
    with pytest.raises(ValueError):
        noise.OrnsteinUhlenbeck(-1, 1)
    with pytest.raises(ValueError):
        ou.sample([0.0], 2, rng)
    with pytest.raises(ValueError):
        ou.sample([0.0, 1.0, 3.0], 2, rng)


def test_telegraph_statistics(rng: np.random.Generator) -> None:
    rtn = noise.RandomTelegraph(amplitude=0.2, rate=0.5)
    t = np.linspace(0, 20, 201)
    x = rtn.sample(t, 1000, rng)
    assert set(np.unique(np.round(x, 12))) == {-0.2, 0.2}
    lag = 10  # 1.0 time unit
    corr = np.mean(x[:, :-lag] * x[:, lag:])
    assert corr == pytest.approx(0.04 * np.exp(-2 * 0.5 * 1.0), rel=0.1)
    assert rtn.spectrum()(0.0) == pytest.approx(0.04 / 0.5)
    with pytest.raises(ValueError):
        noise.RandomTelegraph(1.0, 0.0)


def test_telegraph_ensemble_one_over_f() -> None:
    A = 1e-3
    ens = noise.TelegraphEnsemble.one_over_f(A, 1e-2, 1e2, n_fluctuators=60)
    w = np.geomspace(1e-1, 1e1, 5)
    assert np.allclose(ens.spectrum()(w) * w, A, rtol=0.1)
    x = ens.sample(np.linspace(0, 1, 11), 3, np.random.default_rng(0))
    assert x.shape == (3, 11)
    with pytest.raises(ValueError):
        noise.TelegraphEnsemble([], [])
    with pytest.raises(ValueError):
        noise.TelegraphEnsemble.one_over_f(A, 1.0, 0.5)


def test_monte_carlo_coherence_matches_filter_theory() -> None:
    ou = noise.OrnsteinUhlenbeck(sigma=0.4, tau_c=3.0)
    times = np.array([1.0, 2.0, 4.0])
    rng = np.random.default_rng(42)
    for n in (0, 1):
        mc = noise.simulate_coherence(ou, times, n_samples=4000, n_pulses=n, rng=rng)
        th = noise.coherence_decay(ou.spectrum(), times, n_pulses=n)
        assert np.allclose(mc, th, atol=0.03)
    default = noise.simulate_coherence(ou, [1.0], n_samples=10)
    assert default.shape == (1,)


# ------------------------------------------------------------------ models


def test_noise_model_rates_and_ops() -> None:
    m = mq.NoiseModel(T1=10.0, T2=8.0, n_th=0.1)
    assert m.gamma1 == pytest.approx(0.1)
    assert m.gamma_phi == pytest.approx(1 / 8 - 1 / 20)
    assert m.Tphi == pytest.approx(1 / (1 / 8 - 1 / 20))
    assert len(m.collapse_ops()) == 3
    assert m.collapse_ops(5)[0].shape == (5, 5)
    assert m.collapse_ops(mq.destroy(3))[0].shape == (3, 3)
    free = mq.NoiseModel()
    assert free.collapse_ops() == [] and free.Tphi == np.inf and free.gamma1 == 0.0
    for kwargs in ({"T1": 0.0}, {"T1": 1.0, "T2": 3.0}, {"T1": 1.0, "n_th": -1.0}):
        with pytest.raises(ValueError):
            mq.NoiseModel(**kwargs)  # type: ignore[arg-type]


def test_thermal_noise_model_equilibrium() -> None:
    m = mq.NoiseModel(T1=1.0, n_th=0.5)
    rho = mq.steadystate(0.5 * mq.sigmaz(), m.collapse_ops())
    p_exc = mq.expect(mq.fock_dm(2, 0), rho)
    assert p_exc == pytest.approx(0.5 / 2.0)


# ------------------------------------------------------------------ channels


@pytest.mark.parametrize(
    "kraus",
    [
        noise.amplitude_damping(0.3),
        noise.phase_damping(0.4),
        noise.depolarizing(0.2),
        noise.thermal_relaxation(1.0, 5.0, 3.0, n_th=0.2),
    ],
)
def test_channels_are_cptp(kraus: list[mq.Operator]) -> None:
    assert noise.is_cptp(kraus)


def test_channel_actions(rng: np.random.Generator) -> None:
    plus = (mq.basis(2, 0) + mq.basis(2, 1)).unit()
    out = noise.apply_kraus(plus, noise.depolarizing(1.0))
    assert out.allclose(mq.qeye(2) / 2)
    ad = noise.apply_kraus(mq.basis(2, 0), noise.amplitude_damping(0.25))
    assert mq.expect(mq.fock_dm(2, 0), ad) == pytest.approx(0.75)
    t, T1, T2 = 0.7, 2.0, 1.5
    rho = noise.apply_kraus(plus, noise.thermal_relaxation(t, T1, T2))
    assert abs(rho.full()[0, 1]) == pytest.approx(0.5 * np.exp(-t / T2))
    # consistency with the Lindblad NoiseModel
    me = mq.mesolve(
        None,
        plus,
        [0.0, t],
        mq.NoiseModel(T1=T1, T2=T2).collapse_ops(),
        options=mq.SolverOptions(rtol=1e-10, atol=1e-12),
    ).final_state
    assert me is not None and me.allclose(rho, atol=1e-8)
    S = noise.kraus_to_super(noise.amplitude_damping(0.25))
    r = random_dm(2, rng)
    assert (S @ r).allclose(noise.apply_kraus(r, noise.amplitude_damping(0.25)))
    assert noise.choi_matrix(noise.phase_damping(0.1)).shape == (4, 4)
    assert not noise.is_cptp([2 * k for k in noise.phase_damping(0.1)])
    with pytest.raises(ValueError):
        noise.amplitude_damping(1.5)
    with pytest.raises(ValueError):
        noise.thermal_relaxation(1.0, 1.0, 3.0)
