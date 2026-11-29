"""Anderson disorder and ensemble averages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .._typing import RealArray
from .lattice import System

__all__ = ["DisorderAverage", "anderson", "disorder_average", "thouless_localization_length"]


def anderson(system: System, W: float, rng: np.random.Generator | None = None) -> System:
    r"""Copy of ``system`` with uniform on-site disorder in :math:`[-W/2,\,W/2]`."""
    if W < 0:
        raise ValueError("W must be non-negative")
    rng = rng or np.random.default_rng()
    return system.with_onsite(rng.uniform(-W / 2, W / 2, system.n_sites))


@dataclass(frozen=True)
class DisorderAverage:
    """Statistics of an observable over disorder realisations."""

    samples: RealArray

    @property
    def mean(self) -> float:
        """Sample mean."""
        return float(np.mean(self.samples))

    @property
    def std(self) -> float:
        """Sample standard deviation."""
        return float(np.std(self.samples, ddof=1)) if self.samples.size > 1 else 0.0

    @property
    def sem(self) -> float:
        """Standard error of the mean."""
        return self.std / np.sqrt(self.samples.size)


def disorder_average(
    system: System,
    W: float,
    observable: Callable[[System], float],
    n_samples: int = 100,
    seed: int | None = None,
) -> DisorderAverage:
    """Evaluate ``observable`` on ``n_samples`` independent disorder realisations."""
    rng = np.random.default_rng(seed)
    vals = np.array([observable(anderson(system, W, rng)) for _ in range(n_samples)], dtype=float)
    return DisorderAverage(vals)


def thouless_localization_length(energy: float, W: float, t: float = 1.0) -> float:
    r"""Perturbative 1-D localisation length :math:`\xi = 24(4t^2 - E^2)/W^2`.

    Defined by :math:`\langle\ln T\rangle = -2L/\xi`. Valid for weak disorder
    away from the band centre and edges (Thouless 1979).
    """
    if W <= 0:
        return np.inf
    return float(24 * (4 * t * t - energy * energy) / W**2)
