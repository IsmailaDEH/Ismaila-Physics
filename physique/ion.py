"""Spectre d'un ion piégé dans l'approximation des raies résolues (Ω ≪ ν)."""
import numpy as np
from scipy.special import eval_genlaguerre, gammaln


def rabi(n, m, eta):
    """Ω(n→m)/Ω = e^(−η²/2) η^|m−n| √(n<!/n>!) L_{n<}^{|m−n|}(η²)."""
    n = np.asarray(n)
    lo, hi = np.minimum(n, m), np.maximum(n, m)
    d = np.abs(m - n)
    logp = -eta**2 / 2 + d * np.log(eta) + 0.5 * (gammaln(lo + 1) - gammaln(hi + 1))
    return np.abs(np.exp(logp) * eval_genlaguerre(lo, d, eta**2))


def thermique(nbar, N=None):
    N = N or int(max(30, 15 * (nbar + 1)))
    n = np.arange(N)
    p = (nbar / (nbar + 1)) ** n / (nbar + 1)
    return n, p / p.sum()


def spectre(deltas, nbar, eta, omega, t, nu=1.0):
    """P_e(Δ) : somme sur les raies k = −1, 0, +1 (rouge, porteuse, bleue) de
    formules de Rabi à deux niveaux, chaque raie étant résonante en Δ = kν."""
    n, p = thermique(nbar)
    P = np.zeros_like(deltas, dtype=float)
    for k in (-1, 0, 1):
        m = n + k
        ok = m >= 0
        Om = omega * rabi(n[ok], m[ok], eta)
        det = deltas[:, None] - k * nu
        W2 = Om[None, :] ** 2 + det**2
        P += np.sum(p[ok] * Om**2 / W2 * np.sin(np.sqrt(W2) * t / 2) ** 2, axis=1)
    return np.clip(P, 0, 1)
