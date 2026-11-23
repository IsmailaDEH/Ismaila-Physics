import numpy as np
import pytest

from physique.bell import E_local, E_quantique, S, S_mesure
from physique.ion import rabi, spectre, thermique
from physique.qubit import bloch, population_stationnaire


def test_tsirelson_au_bon_angle():
    assert S(E_quantique, np.pi / 4) == pytest.approx(2 * np.sqrt(2))


def test_modele_local_respecte_bell():
    th = np.linspace(0, np.pi, 721)
    assert np.max(S(E_local, th)) <= 2 + 1e-12


def test_S_mesure_converge():
    s, err = S_mesure(np.pi / 4, 200_000, np.random.default_rng(1))
    assert s == pytest.approx(2 * np.sqrt(2), abs=5 * err)


def test_rabi_limite_lamb_dicke():
    assert rabi(4, 3, 1e-3) == pytest.approx(1e-3 * 2, rel=1e-4)
    assert rabi(4, 5, 1e-3) == pytest.approx(1e-3 * np.sqrt(5), rel=1e-4)


def test_thermique():
    n, p = thermique(2.0)
    assert np.sum(n * p) == pytest.approx(2.0, rel=1e-6)


def test_bande_rouge_vide_au_fondamental():
    d = np.array([-1.0, 1.0])
    eta, om = 0.1, 0.02
    P = spectre(d, 1e-6, eta, om, np.pi / (eta * om))
    assert P[0] < 1e-3 and P[1] > 0.99


def test_rabi_sans_amortissement():
    t = np.linspace(0, 10, 201)
    u, v, w = bloch(t, 0.0, 1.0, 1e9, 1e9)
    assert np.allclose((w + 1) / 2, np.sin(t / 2) ** 2, atol=1e-6)


def test_etat_stationnaire_bloch():
    t = np.linspace(0, 400, 50)
    u, v, w = bloch(t, 0.3, 0.5, 20.0, 15.0)
    assert (w[-1] + 1) / 2 == pytest.approx(population_stationnaire(0.3, 0.5, 20.0, 15.0), abs=1e-6)
