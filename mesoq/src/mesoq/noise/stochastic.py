r"""Classical stochastic noise processes and Monte-Carlo dephasing.

These processes model slow fluctuations of a qubit frequency
:math:`\omega_q + \xi(t)`. Their exact spectra are available through
:meth:`StochasticProcess.spectrum`, so simulations can be compared with
the Gaussian filter-function prediction of :mod:`mesoq.noise.spectra`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from .._typing import ArrayLike, RealArray
from .spectra import Lorentzian, NoiseSpectrum, SumSpectrum, _pulse_times

__all__ = [
    "OrnsteinUhlenbeck",
    "RandomTelegraph",
    "StochasticProcess",
    "TelegraphEnsemble",
    "simulate_coherence",
]


def _check_grid(times: ArrayLike) -> tuple[RealArray, float]:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("times must be a 1-D grid with at least two points")
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-9, atol=0.0) or dt[0] <= 0:
        raise ValueError("times must be uniformly spaced and increasing")
    return t, float(dt[0])


class StochasticProcess(ABC):
    """Stationary classical process ``xi(t)``."""

    @abstractmethod
    def sample(self, times: ArrayLike, n_samples: int, rng: np.random.Generator | None = None) -> RealArray:
        """Realisations on a uniform grid, shape ``(n_samples, len(times))``."""

    @abstractmethod
    def spectrum(self) -> NoiseSpectrum:
        """Exact two-sided spectrum of the process."""


class OrnsteinUhlenbeck(StochasticProcess):
    r"""Gaussian process with :math:`\langle\xi(t)\xi(0)\rangle = \sigma^2 e^{-|t|/\tau_c}`.

    Sampled with the exact discrete update, so there is no time-step error.
    """

    def __init__(self, sigma: float, tau_c: float) -> None:
        if sigma < 0 or tau_c <= 0:
            raise ValueError("need sigma >= 0 and tau_c > 0")
        self.sigma = float(sigma)
        self.tau_c = float(tau_c)

    def sample(self, times: ArrayLike, n_samples: int, rng: np.random.Generator | None = None) -> RealArray:
        rng = rng or np.random.default_rng()
        t, dt = _check_grid(times)
        a = np.exp(-dt / self.tau_c)
        b = self.sigma * np.sqrt(1 - a * a)
        x = np.empty((n_samples, t.size))
        x[:, 0] = self.sigma * rng.standard_normal(n_samples)
        noise = rng.standard_normal((n_samples, t.size - 1))
        for k in range(1, t.size):
            x[:, k] = a * x[:, k - 1] + b * noise[:, k - 1]
        return x

    def spectrum(self) -> Lorentzian:
        return Lorentzian(self.sigma**2, self.tau_c)


class RandomTelegraph(StochasticProcess):
    r"""Symmetric random telegraph noise :math:`\xi = \pm a` switching at the rate :math:`\gamma`.

    The correlation function is :math:`a^2 e^{-2\gamma|t|}`.
    """

    def __init__(self, amplitude: float, rate: float) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.amplitude = float(amplitude)
        self.rate = float(rate)

    def sample(self, times: ArrayLike, n_samples: int, rng: np.random.Generator | None = None) -> RealArray:
        rng = rng or np.random.default_rng()
        t, dt = _check_grid(times)
        p_flip = 0.5 * (1 - np.exp(-2 * self.rate * dt))
        flips = rng.random((n_samples, t.size - 1)) < p_flip
        s0 = rng.choice([-1.0, 1.0], size=(n_samples, 1))
        parity = np.cumsum(flips, axis=1) % 2
        signs = np.concatenate([np.ones((n_samples, 1)), 1.0 - 2.0 * parity], axis=1)
        return self.amplitude * s0 * signs

    def spectrum(self) -> Lorentzian:
        return Lorentzian(self.amplitude**2, 1.0 / (2 * self.rate))


class TelegraphEnsemble(StochasticProcess):
    """Sum of independent telegraph fluctuators (Dutta-Horn model of 1/f noise)."""

    def __init__(self, amplitudes: Sequence[float], rates: Sequence[float]) -> None:
        if len(amplitudes) != len(rates) or not len(rates):
            raise ValueError("amplitudes and rates must be non-empty and of equal length")
        self.fluctuators = [RandomTelegraph(a, g) for a, g in zip(amplitudes, rates, strict=True)]

    @classmethod
    def one_over_f(
        cls, amplitude: float, omega_min: float, omega_max: float, n_fluctuators: int = 40
    ) -> TelegraphEnsemble:
        r"""Fluctuators with log-uniform switching rates reproducing :math:`S(\omega) \simeq A/|\omega|`.

        For :math:`2\gamma_\mathrm{min} \ll |\omega| \ll 2\gamma_\mathrm{max}`
        a log-uniform density of rates gives
        :math:`S(\omega) \simeq \pi N a^2 / (|\omega| \ln(\gamma_\mathrm{max}/\gamma_\mathrm{min}))`.
        """
        if not 0 < omega_min < omega_max or n_fluctuators < 1:
            raise ValueError("need 0 < omega_min < omega_max and n_fluctuators >= 1")
        rates = np.geomspace(omega_min / 2, omega_max / 2, n_fluctuators)
        a2 = amplitude * np.log(omega_max / omega_min) / (np.pi * n_fluctuators)
        return cls([np.sqrt(a2)] * n_fluctuators, rates.tolist())

    def sample(self, times: ArrayLike, n_samples: int, rng: np.random.Generator | None = None) -> RealArray:
        rng = rng or np.random.default_rng()
        return np.sum([f.sample(times, n_samples, rng) for f in self.fluctuators], axis=0)

    def spectrum(self) -> SumSpectrum:
        return SumSpectrum([f.spectrum() for f in self.fluctuators])


def simulate_coherence(
    process: StochasticProcess,
    times: ArrayLike,
    n_samples: int = 2000,
    n_pulses: int = 0,
    pulse_fractions: Sequence[float] | None = None,
    dt: float | None = None,
    rng: np.random.Generator | None = None,
) -> RealArray:
    r"""Monte-Carlo coherence :math:`\langle\cos\varphi(t)\rangle` of a qubit with noisy frequency.

    The accumulated phase is :math:`\varphi(t) = \int_0^t y(t')\xi(t')\,dt'`,
    where :math:`y=\pm1` switches sign at every :math:`\pi` pulse.

    Parameters
    ----------
    times:
        Total sequence durations at which to evaluate the coherence.
    dt:
        Sampling step of the noise (default: ``max(times) / 4000``).
    """
    rng = rng or np.random.default_rng()
    ts = np.asarray(times, dtype=float)
    t_max = float(ts.max())
    step = dt or t_max / 4000
    grid = np.arange(0.0, t_max + step, step)
    xi = process.sample(grid, n_samples, rng)
    # cumulative phase Phi(s) = int_0^s xi (trapezoidal rule)
    Phi = np.concatenate(
        [np.zeros((n_samples, 1)), np.cumsum(0.5 * (xi[:, 1:] + xi[:, :-1]) * step, axis=1)], axis=1
    )
    fr = _pulse_times(n_pulses, pulse_fractions)
    out = np.empty(ts.size)
    for i, tt in enumerate(ts):
        edges = np.concatenate(([0.0], fr, [1.0])) * tt
        idx = edges / step
        lo = np.clip(np.floor(idx).astype(int), 0, grid.size - 2)
        frac = idx - lo
        vals = Phi[:, lo] * (1 - frac) + Phi[:, lo + 1] * frac
        signs = (-1.0) ** np.arange(edges.size - 1)
        phase = np.sum(signs * np.diff(vals, axis=1), axis=1)
        out[i] = float(np.mean(np.cos(phase)))
    return out
