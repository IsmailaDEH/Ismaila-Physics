"""Optional Matplotlib helpers (``pip install mesoq[viz]``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .._typing import ArrayLike
from ..bosonic.phase_space import wigner
from ..core.operator import Operator

__all__ = ["plot_bloch_trajectory", "plot_conductance", "plot_wigner"]


def _axes(ax: Any) -> Any:
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    _, new = plt.subplots()
    return new


def plot_wigner(state: Operator, xvec: ArrayLike | None = None, ax: Any = None, cmap: str = "RdBu_r") -> Any:
    """Wigner function with a symmetric diverging colour map. Returns the axes."""
    ax = _axes(ax)
    x = np.linspace(-5, 5, 201) if xvec is None else np.asarray(xvec, dtype=float)
    W = wigner(state, x, x)
    lim = float(np.max(np.abs(W))) or 1.0
    mesh = ax.pcolormesh(x, x, W, cmap=cmap, vmin=-lim, vmax=lim, shading="auto")
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$p$")
    ax.figure.colorbar(mesh, ax=ax, label=r"$W(x,p)$")
    return ax


def plot_bloch_trajectory(
    times: ArrayLike, sx: ArrayLike, sy: ArrayLike, sz: ArrayLike, ax: Any = None
) -> Any:
    """Bloch-vector components versus time."""
    ax = _axes(ax)
    for comp, lab in zip(
        (sx, sy, sz),
        (r"$\langle\sigma_x\rangle$", r"$\langle\sigma_y\rangle$", r"$\langle\sigma_z\rangle$"),
        strict=True,
    ):
        ax.plot(times, comp, label=lab)
    ax.set_xlabel("time")
    ax.set_ylim(-1.05, 1.05)
    ax.legend()
    return ax


def plot_conductance(
    energies: ArrayLike,
    G: ArrayLike,
    ax: Any = None,
    label: str | None = None,
    steps: Sequence[int] | None = None,
) -> Any:
    r"""Conductance in units of :math:`2e^2/h`, with optional plateau guides."""
    ax = _axes(ax)
    ax.plot(energies, G, label=label)
    for n in steps or ():
        ax.axhline(n, color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel(r"$E$")
    ax.set_ylabel(r"$G\;(2e^2/h)$")
    if label:
        ax.legend()
    return ax
