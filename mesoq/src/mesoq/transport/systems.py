r"""Ready-made mesoscopic devices.

All devices use the nearest-neighbour hopping ``-t``. Square-lattice devices
use the on-site energy ``4t`` so that energies are measured from the band
bottom (continuum limit :math:`E = tk^2`, i.e. :math:`\hbar^2/2m = ta^2`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .lattice import Builder, System, square_lattice_ribbon_lead
from .leads import Lead

__all__ = [
    "buttiker_qpc",
    "chain",
    "constriction",
    "double_barrier",
    "qpc",
    "rectangle",
    "ring",
    "saddle_potential",
]

Potential2D = Callable[[float, float], float]


def chain(
    length: int,
    t: float = 1.0,
    eps: float = 0.0,
    potential: Sequence[float] | Callable[[int], float] | None = None,
) -> System:
    """1-D chain of ``length`` sites between two semi-infinite chain leads.

    Parameters
    ----------
    potential:
        Extra on-site potential ``U(x)`` in the scattering region.
    """
    if length < 1:
        raise ValueError("length must be positive")
    if potential is None:
        U = np.zeros(length)
    elif callable(potential):
        U = np.array([potential(x) for x in range(length)], dtype=float)
    else:
        U = np.asarray(potential, dtype=float)
        if U.shape != (length,):
            raise ValueError("potential must have one value per site")
    b = Builder()
    for x in range(length):
        b.add_site((x,), onsite=eps + U[x])
    for x in range(length - 1):
        b.add_hopping(x, x + 1, -t)
    b.attach_lead(Lead([[eps]], [[-t]], [0], name="left"))
    b.attach_lead(Lead([[eps]], [[-t]], [length - 1], name="right"))
    return b.finalize()


def double_barrier(
    well: int = 10,
    barrier_width: int = 2,
    barrier_height: float = 1.0,
    lead_padding: int = 2,
    t: float = 1.0,
) -> System:
    """Resonant-tunnelling chain: two square barriers enclosing a well of ``well`` sites."""
    pot = (
        [0.0] * lead_padding
        + [barrier_height] * barrier_width
        + [0.0] * well
        + [barrier_height] * barrier_width
        + [0.0] * lead_padding
    )
    return chain(len(pot), t=t, potential=pot)


def rectangle(
    length: int,
    width: int,
    t: float = 1.0,
    potential: Potential2D | None = None,
    shape: Callable[[int, int], bool] | None = None,
    magnetic_field: float = 0.0,
) -> System:
    """Rectangular square-lattice region with ribbon leads on the left and right.

    Parameters
    ----------
    length, width:
        Number of columns (``x``) and rows (``y``).
    potential:
        ``U(x, y)`` in lattice units (``x = 0..length-1``). The leads inherit
        the transverse profile of the first/last column.
    shape:
        Predicate selecting the sites to keep; the first and last columns
        must be complete.
    magnetic_field:
        Uniform field in the Landau gauge (see :meth:`Builder.add_hopping`).
    """
    U: Potential2D = potential or (lambda x, y: 0.0)
    keep = shape or (lambda x, y: True)
    for x in (0, length - 1):
        if not all(keep(x, y) for y in range(width)):
            raise ValueError("the first and last columns must be complete")
    b = Builder()
    for x in range(length):
        for y in range(width):
            if keep(x, y):
                b.add_site((x, y), onsite=4 * t + U(x, y))
    for x in range(length):
        for y in range(width):
            if (x, y) not in b:
                continue
            i = b.site((x, y))
            if (x + 1, y) in b:
                b.add_hopping(i, b.site((x + 1, y)), -t, peierls=magnetic_field)
            if (x, y + 1) in b:
                b.add_hopping(i, b.site((x, y + 1)), -t, peierls=magnetic_field)
    left = [b.site((0, y)) for y in range(width)]
    right = [b.site((length - 1, y)) for y in range(width)]
    # lead at x < 0: its y-coordinates match the system, x positions are -1, -2, ...
    b.attach_lead(
        square_lattice_ribbon_lead(
            width, left, t, [U(0, y) for y in range(width)], direction=-1, flux_per_plaquette=magnetic_field
        )
    )
    b.attach_lead(
        square_lattice_ribbon_lead(
            width,
            right,
            t,
            [U(length - 1, y) for y in range(width)],
            direction=+1,
            flux_per_plaquette=magnetic_field,
        )
    )
    return b.finalize()


def constriction(
    length: int = 30,
    width: int = 20,
    constriction_width: int = 6,
    constriction_length: int = 10,
    t: float = 1.0,
) -> System:
    """Hard-wall quantum point contact: a narrow channel between two wide ribbons."""
    x0 = (length - constriction_length) // 2
    y0 = (width - constriction_width) // 2

    def keep(x: int, y: int) -> bool:
        if x0 <= x < x0 + constriction_length:
            return y0 <= y < y0 + constriction_width
        return True

    return rectangle(length, width, t, shape=keep)


def saddle_potential(
    length: int, width: int, V0: float, omega_x: float, omega_y: float, t: float = 1.0
) -> Potential2D:
    r"""Saddle-point potential :math:`V_0 - \tfrac12 m\omega_x^2X^2 + \tfrac12 m\omega_y^2Y^2`.

    With :math:`m = 1/(2t)` and :math:`X, Y` measured from the centre.
    """
    cx = (length - 1) / 2
    cy = (width - 1) / 2

    def U(x: float, y: float) -> float:
        X = x - cx
        Y = y - cy
        return V0 + (omega_y**2 * Y**2 - omega_x**2 * X**2) / (4 * t)

    return U


def qpc(
    width: int = 40,
    length: int = 40,
    V0: float = 0.0,
    omega_x: float = 0.1,
    omega_y: float = 0.2,
    t: float = 1.0,
) -> System:
    r"""Saddle-point quantum point contact (Büttiker, PRB 41, 7906 (1990)).

    In the continuum limit the transmission of transverse mode :math:`n` is
    :math:`T_n = 1/(1 + e^{-\pi\epsilon_n})` with
    :math:`\epsilon_n = 2[E - \omega_y(n+\tfrac12) - V_0]/\omega_x`, which
    :func:`buttiker_qpc` evaluates.
    """
    U = saddle_potential(length, width, V0, omega_x, omega_y, t)
    return rectangle(length, width, t, potential=U)


def buttiker_qpc(
    energy: float | np.ndarray,
    V0: float | np.ndarray,
    omega_x: float,
    omega_y: float,
    n_max: int = 50,
) -> np.ndarray:
    r"""Analytic saddle-point conductance in units of :math:`2e^2/h` (``energy`` and ``V0`` broadcast)."""
    E, V = np.broadcast_arrays(np.asarray(energy, dtype=float), np.asarray(V0, dtype=float))
    n = np.arange(n_max).reshape((-1,) + (1,) * E.ndim)
    eps = 2 * (E[None] - omega_y * (n + 0.5) - V[None]) / omega_x
    return np.sum(1.0 / (1.0 + np.exp(np.clip(-np.pi * eps, -700, 700))), axis=0)


def ring(
    outer_radius: float = 12.0,
    inner_radius: float = 7.0,
    lead_width: int = 5,
    arm_length: int = 4,
    flux: float = 0.0,
    t: float = 1.0,
) -> System:
    r"""Aharonov-Bohm ring on the square lattice with two ribbon leads.

    The magnetic flux :math:`\Phi` (in units of :math:`\Phi_0 = h/e`) threads
    the hole only: every bond of the upper arm that crosses the line
    :math:`X = 1/2` carries the phase :math:`e^{2\pi i\Phi}`, so the arms
    themselves are field free and the transmission is exactly periodic in
    :math:`\Phi` with period 1.
    """
    R = int(np.ceil(outer_radius))
    half = (lead_width - 1) / 2
    xmax = R + arm_length

    def inside(X: int, Y: int) -> bool:
        r = np.hypot(X, Y)
        in_annulus = inner_radius <= r <= outer_radius
        in_arm = abs(Y) <= half and abs(X) >= 0.5 * (inner_radius + outer_radius)
        return bool(in_annulus or in_arm)

    b = Builder()
    for X in range(-xmax, xmax + 1):
        for Y in range(-R, R + 1):
            if inside(X, Y):
                b.add_site((X, Y), onsite=4 * t)
    phase = np.exp(2j * np.pi * flux)
    for X in range(-xmax, xmax + 1):
        for Y in range(-R, R + 1):
            if (X, Y) not in b:
                continue
            i = b.site((X, Y))
            if (X + 1, Y) in b:
                hop = -t * (phase if (X == 0 and Y > 0) else 1.0)
                b.add_hopping(i, b.site((X + 1, Y)), hop)
            if (X, Y + 1) in b:
                b.add_hopping(i, b.site((X, Y + 1)), -t)
    ys = [Y for Y in range(-R, R + 1) if abs(Y) <= half]
    left = [b.site((-xmax, Y)) for Y in ys]
    right = [b.site((xmax, Y)) for Y in ys]
    b.attach_lead(square_lattice_ribbon_lead(len(ys), left, t, direction=-1))
    b.attach_lead(square_lattice_ribbon_lead(len(ys), right, t, direction=+1))
    return b.finalize()
