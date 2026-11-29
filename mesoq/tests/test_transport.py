"""Mesoscopic transport validated against analytic results."""

from __future__ import annotations

import numpy as np
import pytest

import mesoq.transport as tr
from mesoq.transport import systems


def test_chain_self_energy_matches_decimation() -> None:
    for E in (-1.5, 0.3, 2.5, -3.0):
        g = tr.surface_green_function(E, np.array([[0.0]]), np.array([[-1.0]]))
        assert g[0, 0] == pytest.approx(tr.chain_self_energy(E, 1.0), abs=1e-8)


def test_multimode_self_energy_is_diagonal_in_transverse_modes() -> None:
    W = 6
    lead = tr.square_lattice_ribbon_lead(W, list(range(W)))
    ev, U = np.linalg.eigh(lead.H0)
    for E in (0.4, 1.7, 3.3):
        S = U.conj().T @ lead.self_energy(E) @ U
        expected = [tr.chain_self_energy(E, 1.0, e) for e in ev]
        assert np.allclose(np.diag(S), expected, atol=1e-8)
        assert np.allclose(S - np.diag(np.diag(S)), 0, atol=1e-8)
        # decimation agrees with the mode construction
        gs = tr.surface_green_function(E, lead.H0, lead.V, eta=1e-9)
        assert np.allclose(lead.V @ gs @ lead.V.conj().T, lead.self_energy(E), atol=1e-6)
    assert lead.self_energy(0.4) is lead.self_energy(0.4)  # cached


def test_lead_validation_and_bands() -> None:
    with pytest.raises(ValueError):
        tr.Lead(np.eye(2), np.eye(3), [0, 1])
    with pytest.raises(ValueError):
        tr.Lead([[0, 1], [0, 0]], np.eye(2), [0, 1])
    with pytest.raises(ValueError):
        tr.Lead(np.eye(2), np.eye(2), [0])
    lead = tr.Lead([[0.0]], [[-1.0]], [0])
    k = np.linspace(-np.pi, np.pi, 5)
    assert np.allclose(lead.bands(k).ravel(), -2 * np.cos(k))
    assert lead.n_modes(0.0) == 1 and lead.n_modes(3.0) == 0 and lead.width == 1
    # singular hopping forces the decimation / band-counting fallback
    H0 = np.array([[0.0, -1.0], [-1.0, 0.0]])
    V = np.array([[0.0, 0.0], [-1.0, 0.0]])  # only one bond between cells: SSH-like
    sing = tr.Lead(H0, V, [0, 1])
    assert sing.n_modes(0.5) == 1
    sigma = sing.self_energy(0.5)
    assert sigma.shape == (2, 2) and np.all(np.linalg.eigvalsh(sing.gamma(0.5)) > -1e-10)
    modes = tr.Lead(np.zeros((1, 1)) + 0j, [[-1.0 + 0.0j]], [0]).modes(0.5)
    assert modes.n_propagating == 1 and modes.velocities[0] > 0


def test_clean_chain_transmits_perfectly() -> None:
    c = systems.chain(12)
    assert [tr.transmission(c, E) for E in (-1.9, -0.5, 0.0, 1.2)] == pytest.approx([1.0] * 4)
    assert tr.transmission(c, 2.5) == pytest.approx(0.0, abs=1e-12)
    pot = systems.chain(5, potential=lambda x: 0.0)
    assert tr.transmission(pot, 0.3) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        systems.chain(0)
    with pytest.raises(ValueError):
        systems.chain(3, potential=[0.0, 1.0])


def test_single_barrier_analytic() -> None:
    # delta barrier of height U on one site: T = 1 / (1 + (U / (2 t sin k))^2)
    U = 0.7
    c = systems.chain(5, potential=[0, 0, U, 0, 0])
    for E in (-1.0, 0.0, 0.8):
        k = np.arccos(-E / 2)
        assert tr.transmission(c, E) == pytest.approx(1 / (1 + (U / (2 * np.sin(k))) ** 2), rel=1e-9)


def test_double_barrier_resonance() -> None:
    d = systems.double_barrier(well=10, barrier_width=2, barrier_height=1.0)
    E = np.linspace(-1.9, 1.9, 1500)
    T = tr.conductance(d, E)
    assert T.max() == pytest.approx(1.0, abs=1e-3)  # symmetric barriers: perfect resonance
    assert T.min() < 0.05


def test_ribbon_quantised_conductance() -> None:
    s = systems.rectangle(6, 8)
    for E in (0.2, 0.8, 1.5, 4.0):
        assert tr.transmission(s, E) == pytest.approx(s.leads[0].n_modes(E), abs=1e-6)


def test_hard_wall_constriction_plateaus() -> None:
    s = systems.constriction(30, 30, 8, 12)
    E = np.array([0.25, 0.45, 0.8])
    G = tr.conductance(s, E)
    assert np.allclose(G, np.round(G), atol=0.1)
    assert np.all(np.diff(np.round(G)) >= 0)
    with pytest.raises(ValueError):
        systems.rectangle(5, 5, shape=lambda x, y: x != 0)


def test_saddle_qpc_matches_buttiker_on_plateaus() -> None:
    wx, wy, E = 0.08, 0.16, 0.9
    for V0 in (0.6, 0.4, 0.1):
        G = tr.transmission(systems.qpc(60, 60, V0, wx, wy), E)
        assert pytest.approx(float(tr.buttiker_qpc(E, V0, wx, wy)), abs=0.05) == G
    assert tr.buttiker_qpc(np.array([0.1, 0.9]), 0.0, wx, wy).shape == (2,)


def test_aharonov_bohm_periodicity_and_onsager() -> None:
    E = 0.5
    T = [tr.transmission(systems.ring(flux=f), E) for f in (0.0, 0.3, 1.0, 1.3, -0.3)]
    assert T[0] == pytest.approx(T[2], abs=1e-10)
    assert T[1] == pytest.approx(T[3], abs=1e-10)
    assert T[1] == pytest.approx(T[4], abs=1e-10)  # two-terminal: T(phi) = T(-phi)
    assert T[0] != pytest.approx(T[1], abs=1e-3)


def test_three_terminal_onsager_and_current_conservation() -> None:
    def tjunction(B: float) -> tr.System:
        b = tr.Builder()
        L, W = 12, 6
        for x in range(L):
            for y in range(W):
                b.add_site((x, y), onsite=4.0)
        for x in range(L):
            for y in range(W):
                i = b.site((x, y))
                if x + 1 < L:
                    b.add_hopping(i, b.site((x + 1, y)), -1.0, peierls=B)
                if y + 1 < W:
                    b.add_hopping(i, b.site((x, y + 1)), -1.0, peierls=B)
        left = [b.site((0, y)) for y in range(W)]
        right = [b.site((L - 1, y)) for y in range(W)]
        b.attach_lead(tr.square_lattice_ribbon_lead(W, left, direction=-1, flux_per_plaquette=B))
        b.attach_lead(tr.square_lattice_ribbon_lead(W, right, direction=+1, flux_per_plaquette=B))
        top = [b.site((x, W - 1)) for x in range(3, 9)]
        b.attach_lead(tr.Lead(4.0 * np.eye(6) - np.eye(6, k=1) - np.eye(6, k=-1), -np.eye(6), top))
        return b.finalize()

    Tp = tr.transmission_matrix(tjunction(0.0), 0.7)
    assert np.allclose(Tp, Tp.T, atol=1e-8)  # reciprocity at zero field
    # Onsager with field only inside the scattering region
    TB = tr.transmission_matrix(tjunction(0.05), 0.7)
    TmB = tr.transmission_matrix(tjunction(-0.05), 0.7)
    off = ~np.eye(3, dtype=bool)
    assert np.allclose(TB[off], TmB.T[off], atol=1e-8)
    assert tr.transmission(tjunction(0.05), 0.7, (0, 2)) == pytest.approx(TB[2, 0])
    I = tr.buttiker_currents(TB, [1.0, 0.0, 0.3])
    assert I.sum() == pytest.approx(0.0, abs=1e-10)


def test_rgf_matches_sparse_solver() -> None:
    W, L, E = 5, 8, 0.9
    rng = np.random.default_rng(0)
    U = rng.uniform(-0.5, 0.5, (L, W))
    s = systems.rectangle(L, W, potential=lambda x, y: U[int(x), int(y)])
    T_sparse = tr.transmission(s, E)
    hy = -np.eye(W, k=1) - np.eye(W, k=-1)
    slices = [np.diag(4.0 + U[x]) + hy for x in range(L)]
    couplings = [-np.eye(W) for _ in range(L - 1)]
    T_rgf = tr.rgf_transmission(slices, couplings, s.leads[0], s.leads[1], E)
    assert T_rgf == pytest.approx(T_sparse, abs=1e-9)
    single = tr.rgf_greens_corner(slices[:1], [], s.leads[0].self_energy(E), s.leads[1].self_energy(E), E)
    assert single.shape == (W, W)
    with pytest.raises(ValueError):
        tr.rgf_greens_corner(slices, couplings[:-1], s.leads[0].self_energy(E), s.leads[1].self_energy(E), E)


def test_greens_function_ldos_and_large_systems() -> None:
    c = systems.chain(3)
    G = tr.greens_function(c, 0.0)
    assert G.shape == (3, 3)
    rho = tr.ldos(c, 0.0)
    # infinite clean chain: LDOS = 1 / (pi sqrt(4 - E^2))
    assert np.allclose(rho, 1 / (np.pi * 2), rtol=1e-6)
    big = systems.chain(450)
    assert tr.transmission(big, 0.4) == pytest.approx(1.0)
    assert np.allclose(tr.ldos(systems.chain(401), 0.0)[:3], 1 / (2 * np.pi), rtol=1e-6)


def test_finite_temperature_and_current() -> None:
    E = np.linspace(-3, 3, 3001)
    T = np.where(E > 0, 1.0, 0.0)
    G0 = tr.finite_temperature_conductance(E, T, [0.5, -0.5], 0.0)
    assert np.allclose(G0, [1.0, 0.0])
    GT = tr.finite_temperature_conductance(E, T, [0.0], 0.1)
    assert GT[0] == pytest.approx(0.5, abs=5e-3)  # grid step at E = 0
    I = tr.current(E, np.ones_like(E), 0.2, -0.2, 0.0)
    assert pytest.approx(0.4, abs=1e-2) == I
    IT = tr.current(E, np.ones_like(E), 0.2, -0.2, 0.05)
    assert pytest.approx(0.4, abs=1e-3) == IT
    assert np.allclose(tr.fermi([-1.0, 0.0, 1.0], 0.0, 0.0), [1.0, 0.5, 0.0])


def test_anderson_localisation_matches_thouless() -> None:
    E, W, L = 0.5, 1.0, 150
    xi = tr.thouless_localization_length(E, W)
    avg = tr.disorder_average(systems.chain(L), W, lambda s: np.log(tr.transmission(s, E)), 120, seed=3)
    assert avg.mean == pytest.approx(-2 * L / xi, rel=0.12)
    assert avg.std > 0 and avg.sem < avg.std
    assert tr.thouless_localization_length(E, 0.0) == np.inf
    assert tr.DisorderAverage(np.array([1.0])).std == 0.0
    with pytest.raises(ValueError):
        tr.anderson(systems.chain(3), -1.0)
    assert tr.anderson(systems.chain(3), 0.5).n_sites == 3


def test_builder_errors_and_labels() -> None:
    b = tr.Builder()
    i = b.add_site((0, 0), label="a")
    j = b.add_site((1, 0))
    assert b.site("a") == i and "a" in b
    with pytest.raises(ValueError):
        b.add_site((2, 0), label="a")
    with pytest.raises(ValueError):
        b.add_hopping(i, i, 1.0)
    b.set_onsite(j, 0.2)
    b.add_hopping(i, j, -1.0)
    with pytest.raises(ValueError):
        b.attach_lead(tr.Lead([[0.0]], [[-1.0]], [7]))
    s = b.finalize()
    assert s.labels == ("a", (1.0, 0.0)) and s.positions.shape == (2, 2)
    assert s.H.toarray()[1, 1] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        s.with_onsite([0.0])
    with pytest.raises(ValueError):
        tr.Builder().finalize()
    lead = tr.square_lattice_ribbon_lead(3, [0, 1, 2], potential=lambda y: 0.1 * y)
    assert lead.H0[2, 2] == pytest.approx(4.2)
