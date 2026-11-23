"""Corrélations de Bell–CHSH : singulet quantique contre variables cachées locales."""
import numpy as np


def E_quantique(a, b):
    """Singulet : E(a, b) = −cos(a − b)."""
    return -np.cos(a - b)


def E_local(a, b):
    """Modèle local déterministe de Bell (spin le long d'un vecteur caché) :
    E = −1 + 2|a − b|/π, pour |a − b| ≤ π."""
    d = np.abs(np.angle(np.exp(1j * (a - b))))
    return -1 + 2 * d / np.pi


def S(E, theta):
    """Réglages a = 0, b = θ, a' = 2θ, b' = 3θ :
    S = |E(a,b) − E(a,b') + E(a',b) + E(a',b')|."""
    a, b, ap, bp = 0.0, theta, 2 * theta, 3 * theta
    return np.abs(E(a, b) - E(a, bp) + E(ap, b) + E(ap, bp))


def S_mesure(theta, tirs, rng):
    """S estimé avec un nombre fini de paires : chaque corrélation est la
    moyenne de ±1 tirés avec P(+1) = (1 + E)/2. Renvoie (S, écart-type)."""
    a, b, ap, bp = 0.0, theta, 2 * theta, 3 * theta
    signes = (1, -1, 1, 1)
    Ss, var = 0.0, 0.0
    for s, (x, y) in zip(signes, ((a, b), (a, bp), (ap, b), (ap, bp))):
        e = E_quantique(x, y)
        k = rng.binomial(tirs, (1 + e) / 2)
        e_hat = 2 * k / tirs - 1
        Ss += s * e_hat
        var += (1 - e_hat**2) / tirs
    return abs(Ss), np.sqrt(var)
