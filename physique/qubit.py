"""Équations de Bloch optiques d'un qubit piloté avec T1 et T2."""
import numpy as np
from scipy.integrate import solve_ivp


def bloch(t, delta, omega, T1, T2, r0=(0.0, 0.0, -1.0)):
    """Vecteur de Bloch (u, v, w) ; w = −1 : état fondamental.

    du/dt = −u/T2 − Δ v
    dv/dt = −v/T2 + Δ u − Ω w
    dw/dt = −(w + 1)/T1 + Ω v
    """
    def f(_, r):
        u, v, w = r
        return [-u / T2 - delta * v, -v / T2 + delta * u - omega * w, -(w + 1) / T1 + omega * v]

    sol = solve_ivp(f, (t[0], t[-1]), r0, t_eval=t, rtol=1e-9, atol=1e-11)
    return sol.y


def population_stationnaire(delta, omega, T1, T2):
    """ρ_ee = ½ s/(1 + s), s = Ω² T1 T2 / (1 + Δ² T2²)."""
    s = omega**2 * T1 * T2 / (1 + delta**2 * T2**2)
    return 0.5 * s / (1 + s)
