r"""Noise power spectral densities and dephasing filter functions.

All spectra are **two-sided** power spectral densities in angular frequency,

.. math::
   S(\omega) = \int_{-\infty}^{\infty} d\tau\, e^{i\omega\tau}\langle \xi(\tau)\xi(0)\rangle .

For a qubit whose frequency fluctuates as :math:`\omega_q + \xi(t)`, the
coherence after a sequence with filter :math:`\tilde F(\omega)` is
:math:`|\langle\sigma_+\rangle| \propto e^{-\chi}`, with (Gaussian noise)

.. math::
   \chi(t) = \frac{1}{2}\int_{-\infty}^{\infty}\frac{d\omega}{2\pi} S(\omega)\,|\tilde F(\omega)|^2 .
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from .._typing import ArrayLike, RealArray

__all__ = [
    "Lorentzian",
    "NoiseSpectrum",
    "Ohmic",
    "OneOverF",
    "SumSpectrum",
    "WhiteNoise",
    "coherence_decay",
    "dephasing_exponent",
    "filter_function",
]


class NoiseSpectrum(ABC):
    r"""Base class of noise spectra: a vectorised callable :math:`S(\omega)`."""

    @abstractmethod
    def __call__(self, omega: ArrayLike) -> RealArray:
        """Evaluate the spectrum at angular frequencies ``omega``."""

    def __add__(self, other: NoiseSpectrum) -> SumSpectrum:
        if not isinstance(other, NoiseSpectrum):
            return NotImplemented
        return SumSpectrum([self, other])

    @property
    def low_frequency_scale(self) -> float:
        """Smallest frequency at which the spectrum has structure (``inf`` if none).

        Used to choose integration grids.
        """
        return np.inf


class SumSpectrum(NoiseSpectrum):
    """Sum of independent noise sources."""

    def __init__(self, parts: Sequence[NoiseSpectrum]) -> None:
        flat: list[NoiseSpectrum] = []
        for p in parts:
            flat.extend(p.parts if isinstance(p, SumSpectrum) else [p])
        self.parts: list[NoiseSpectrum] = flat

    def __call__(self, omega: ArrayLike) -> RealArray:
        w = np.asarray(omega, dtype=float)
        return np.sum([p(w) for p in self.parts], axis=0)

    @property
    def low_frequency_scale(self) -> float:
        return min(p.low_frequency_scale for p in self.parts)

    def __repr__(self) -> str:
        return " + ".join(repr(p) for p in self.parts)


class WhiteNoise(NoiseSpectrum):
    r"""Frequency-independent spectrum :math:`S(\omega) = \gamma`."""

    def __init__(self, gamma: float) -> None:
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.gamma = float(gamma)

    def __call__(self, omega: ArrayLike) -> RealArray:
        return np.full_like(np.asarray(omega, dtype=float), self.gamma)

    def __repr__(self) -> str:
        return f"WhiteNoise(gamma={self.gamma})"


class Lorentzian(NoiseSpectrum):
    r"""Spectrum of an exponentially correlated process (Ornstein-Uhlenbeck, telegraph).

    :math:`\langle\xi(\tau)\xi(0)\rangle = \sigma^2 e^{-|\tau|/\tau_c}` gives
    :math:`S(\omega) = 2\sigma^2\tau_c / (1 + \omega^2\tau_c^2)`.
    """

    def __init__(self, variance: float, correlation_time: float) -> None:
        if variance < 0 or correlation_time <= 0:
            raise ValueError("variance must be >= 0 and correlation_time > 0")
        self.variance = float(variance)
        self.correlation_time = float(correlation_time)

    def __call__(self, omega: ArrayLike) -> RealArray:
        w = np.asarray(omega, dtype=float)
        tc = self.correlation_time
        return 2 * self.variance * tc / (1 + (w * tc) ** 2)

    @property
    def low_frequency_scale(self) -> float:
        return 1.0 / self.correlation_time

    def __repr__(self) -> str:
        return f"Lorentzian(variance={self.variance}, correlation_time={self.correlation_time})"


class Ohmic(NoiseSpectrum):
    r"""Ohmic bosonic bath with exponential cutoff at temperature ``T`` (k_B = ħ = 1).

    .. math::
       S(\omega) = \frac{\eta\,\omega\, e^{-|\omega|/\omega_c}}{1 - e^{-\omega/T}},

    i.e. :math:`J(\omega)[n_\mathrm{th}(\omega)+1]` for :math:`\omega>0`
    (emission) and :math:`J(|\omega|)n_\mathrm{th}(|\omega|)` for
    :math:`\omega<0` (absorption), satisfying detailed balance.
    """

    def __init__(self, eta: float, omega_c: float, temperature: float = 0.0) -> None:
        if eta < 0 or omega_c <= 0 or temperature < 0:
            raise ValueError("need eta >= 0, omega_c > 0, temperature >= 0")
        self.eta = float(eta)
        self.omega_c = float(omega_c)
        self.temperature = float(temperature)

    def __call__(self, omega: ArrayLike) -> RealArray:
        w = np.asarray(omega, dtype=float)
        J = self.eta * w * np.exp(-np.abs(w) / self.omega_c)
        T = self.temperature
        if T == 0:
            return np.where(w > 0, J, 0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = J / (-np.expm1(-w / T))
        return np.where(np.abs(w) < 1e-14, self.eta * T, out)

    def __repr__(self) -> str:
        return f"Ohmic(eta={self.eta}, omega_c={self.omega_c}, temperature={self.temperature})"


class OneOverF(NoiseSpectrum):
    r"""1/f noise :math:`S(\omega) = A/|\omega|` between infrared and ultraviolet cutoffs.

    Below ``omega_ir`` the spectrum saturates at :math:`A/\omega_\mathrm{ir}`;
    above ``omega_uv`` it vanishes.
    """

    def __init__(self, amplitude: float, omega_ir: float, omega_uv: float = np.inf) -> None:
        if amplitude < 0 or omega_ir <= 0 or omega_uv <= omega_ir:
            raise ValueError("need amplitude >= 0 and 0 < omega_ir < omega_uv")
        self.amplitude = float(amplitude)
        self.omega_ir = float(omega_ir)
        self.omega_uv = float(omega_uv)

    def __call__(self, omega: ArrayLike) -> RealArray:
        w = np.abs(np.asarray(omega, dtype=float))
        out = self.amplitude / np.maximum(w, self.omega_ir)
        return np.where(w <= self.omega_uv, out, 0.0)

    @property
    def low_frequency_scale(self) -> float:
        return self.omega_ir

    def __repr__(self) -> str:
        return f"OneOverF(amplitude={self.amplitude}, omega_ir={self.omega_ir}, omega_uv={self.omega_uv})"


def _pulse_times(n_pulses: int, pulse_fractions: Sequence[float] | np.ndarray | None) -> np.ndarray:
    if pulse_fractions is not None:
        fr = np.sort(np.asarray(pulse_fractions, dtype=float))
        if fr.size and (fr[0] <= 0 or fr[-1] >= 1):
            raise ValueError("pulse fractions must lie strictly between 0 and 1")
        return fr
    if n_pulses < 0:
        raise ValueError("n_pulses must be non-negative")
    # CPMG: pulses at (j - 1/2)/n
    return (np.arange(1, n_pulses + 1) - 0.5) / n_pulses if n_pulses else np.empty(0)


def filter_function(
    omega: ArrayLike,
    t: float,
    n_pulses: int = 0,
    pulse_fractions: Sequence[float] | np.ndarray | None = None,
) -> RealArray:
    r"""Filter :math:`|\tilde F(\omega)|^2` of a sequence of ideal :math:`\pi` pulses.

    ``n_pulses=0`` is Ramsey, ``1`` Hahn echo, ``n`` CPMG; arbitrary positions
    may be passed as ``pulse_fractions`` (in units of the total time ``t``).
    """
    w = np.asarray(omega, dtype=float)
    fr = _pulse_times(n_pulses, pulse_fractions)
    edges = np.concatenate(([0.0], fr, [1.0])) * t
    signs = (-1.0) ** np.arange(edges.size - 1)
    small = np.abs(w) < 1e-12
    ws = np.where(small, 1.0, w)
    F = np.zeros_like(ws, dtype=complex)
    for s, a, b in zip(signs, edges[:-1], edges[1:], strict=True):
        F += s * (np.exp(1j * ws * b) - np.exp(1j * ws * a)) / (1j * ws)
    F0 = float(np.sum(signs * np.diff(edges)))
    out = np.abs(F) ** 2
    return np.where(small, F0**2, out)


def dephasing_exponent(
    spectrum: NoiseSpectrum,
    t: ArrayLike,
    n_pulses: int = 0,
    pulse_fractions: Sequence[float] | np.ndarray | None = None,
    points_per_period: int = 40,
    periods: int = 400,
) -> RealArray:
    r"""Gaussian dephasing exponent :math:`\chi(t)` (coherence :math:`\propto e^{-\chi}`).

    The integral is evaluated on a log grid at low frequency, a uniform grid
    resolving the filter oscillations up to ``periods`` periods, and an
    oscillation-averaged tail beyond.

    Examples
    --------
    >>> import mesoq as mq
    >>> chi = mq.noise.dephasing_exponent(mq.noise.WhiteNoise(2.0), [1.0])
    >>> round(float(chi[0]), 3)  # gamma t / 2
    1.0
    """
    ts = np.atleast_1d(np.asarray(t, dtype=float))
    fr = _pulse_times(n_pulses, pulse_fractions)
    n_edges = fr.size + 2
    tail_weight = 2.0 + 4.0 * fr.size  # mean of |F|^2 w^2 over fast oscillations
    out = np.empty(ts.size)
    for i, tt in enumerate(ts):
        if tt <= 0:
            out[i] = 0.0
            continue
        scale = 2 * np.pi * (n_edges - 1) / tt
        dw = scale / points_per_period
        w_max = periods * scale
        w_lo = min(1e-4 / tt, 1e-2 * spectrum.low_frequency_scale)
        w_log = np.geomspace(w_lo, dw, 400, endpoint=False)
        w_lin = np.arange(dw, w_max, dw / 1.0)
        grid = np.concatenate(([0.0], w_log, w_lin))
        integrand = np.multiply(spectrum(grid), filter_function(grid, tt, pulse_fractions=fr))
        low = np.trapezoid(integrand, grid)
        w_tail = np.geomspace(w_max, w_max * 1e6, 600)
        tail = np.trapezoid(spectrum(w_tail) * tail_weight / w_tail**2, w_tail)
        # chi = 1/2 * (1/2pi) * 2 * int_0^inf  (spectra are even in |omega| here)
        out[i] = (low + tail) / (2 * np.pi)
    return out


def coherence_decay(
    spectrum: NoiseSpectrum,
    t: ArrayLike,
    n_pulses: int = 0,
    pulse_fractions: Sequence[float] | np.ndarray | None = None,
) -> RealArray:
    r"""Coherence :math:`e^{-\chi(t)}` for Gaussian noise."""
    return np.exp(-dephasing_exponent(spectrum, t, n_pulses, pulse_fractions))
