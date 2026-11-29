"""Least-squares fits of standard qubit characterisation experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from .._typing import ArrayLike, RealArray

__all__ = ["FitResult", "fit_damped_cosine", "fit_exponential", "fit_stretched_exponential", "fit_t1"]


@dataclass(frozen=True)
class FitResult:
    """Best-fit parameters and one-sigma uncertainties."""

    params: dict[str, float]
    errors: dict[str, float]

    def __getitem__(self, key: str) -> float:
        return self.params[key]


def _pack(names: list[str], popt: np.ndarray, pcov: np.ndarray) -> FitResult:
    err = np.sqrt(np.abs(np.diag(pcov))) if np.all(np.isfinite(pcov)) else np.full(len(names), np.nan)
    return FitResult(
        dict(zip(names, map(float, popt), strict=True)), dict(zip(names, map(float, err), strict=True))
    )


def fit_exponential(t: ArrayLike, y: ArrayLike) -> FitResult:
    r"""Fit :math:`y = A\,e^{-t/\tau} + C`."""
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    A0 = yy[0] - yy[-1]
    tau0 = (tt[-1] - tt[0]) / 3 or 1.0

    def f(x: RealArray, A: float, tau: float, C: float) -> RealArray:
        return A * np.exp(-x / tau) + C

    popt, pcov = curve_fit(f, tt, yy, p0=[A0, tau0, yy[-1]], maxfev=20000)
    return _pack(["A", "tau", "C"], popt, pcov)


def fit_t1(t: ArrayLike, population: ArrayLike) -> FitResult:
    """Alias of :func:`fit_exponential` for energy-relaxation data (``tau`` = T1)."""
    return fit_exponential(t, population)


def fit_stretched_exponential(t: ArrayLike, y: ArrayLike) -> FitResult:
    r"""Fit :math:`y = A\,e^{-(t/\tau)^\beta}`.

    :math:`\beta = 1` for Markovian decay, :math:`\beta = 2` for quasi-static noise.
    """
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)

    def f(x: RealArray, A: float, tau: float, beta: float) -> RealArray:
        return A * np.exp(-((x / tau) ** beta))

    idx = int(np.argmin(np.abs(yy - yy[0] / np.e)))
    tau0 = float(tt[idx]) if tt[idx] > 0 else float(tt[-1])
    popt, pcov = curve_fit(f, tt, yy, p0=[yy[0], tau0, 1.5], bounds=([0, 0, 0.3], [np.inf, np.inf, 4.0]))
    return _pack(["A", "tau", "beta"], popt, pcov)


def fit_damped_cosine(t: ArrayLike, y: ArrayLike, freq_guess: float | None = None) -> FitResult:
    r"""Fit Ramsey/Rabi fringes :math:`y = A\,e^{-t/\tau}\cos(2\pi f t + \phi) + C`."""
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    if freq_guess is None:
        spec = np.abs(np.fft.rfft(yy - yy.mean()))
        freqs = np.fft.rfftfreq(tt.size, tt[1] - tt[0])
        freq_guess = float(freqs[1 + int(np.argmax(spec[1:]))])

    def f(x: RealArray, A: float, tau: float, fr: float, phi: float, C: float) -> RealArray:
        return A * np.exp(-x / tau) * np.cos(2 * np.pi * fr * x + phi) + C

    p0 = [(yy.max() - yy.min()) / 2, (tt[-1] - tt[0]) / 2, freq_guess, 0.0, yy.mean()]
    popt, pcov = curve_fit(f, tt, yy, p0=p0, maxfev=20000)
    return _pack(["A", "tau", "f", "phi", "C"], popt, pcov)
