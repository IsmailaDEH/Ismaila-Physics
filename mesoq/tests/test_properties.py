"""Property-based tests (hypothesis): physical invariants on random inputs."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import mesoq as mq
from mesoq import noise
from mesoq.transport import systems, transmission

seeds = st.integers(min_value=0, max_value=2**32 - 1)
dims = st.integers(min_value=2, max_value=5)


def _rand_herm(n: int, rng: np.random.Generator) -> mq.Operator:
    m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return mq.Operator((m + m.conj().T) / 2)


def _rand_dm(n: int, rng: np.random.Generator) -> mq.Operator:
    m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    r = m @ m.conj().T
    return mq.Operator(r / np.trace(r))


@settings(max_examples=25, deadline=None)
@given(seed=seeds, n=dims, n_c=st.integers(min_value=0, max_value=3))
def test_lindblad_preserves_trace_hermiticity_positivity(seed: int, n: int, n_c: int) -> None:
    rng = np.random.default_rng(seed)
    H = _rand_herm(n, rng)
    c_ops = [mq.Operator(0.3 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))) for _ in range(n_c)]
    rho0 = _rand_dm(n, rng)
    res = mq.mesolve(H, rho0, [0.0, 0.7], c_ops, options=mq.SolverOptions(rtol=1e-9, atol=1e-11))
    rho = res.final_state
    assert rho is not None
    assert abs(rho.tr() - 1) < 1e-7
    assert rho.isherm or np.allclose(rho.full(), rho.full().conj().T, atol=1e-8)
    assert np.linalg.eigvalsh(0.5 * (rho.full() + rho.full().conj().T)).min() > -1e-7


@settings(max_examples=25, deadline=None)
@given(seed=seeds, n=dims)
def test_steady_state_is_a_fixed_point(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    H = _rand_herm(n, rng)
    c = [mq.Operator(rng.normal(size=(n, n)) + 0j)]
    L = mq.liouvillian(H, c)
    rho = mq.steadystate(L)
    assert np.allclose((L @ rho).full(), 0, atol=1e-8)


@settings(max_examples=30, deadline=None)
@given(p=st.floats(0, 1), g=st.floats(0, 1), lam=st.floats(0, 1))
def test_channels_cptp(p: float, g: float, lam: float) -> None:
    for kraus in (noise.depolarizing(p), noise.amplitude_damping(g), noise.phase_damping(lam)):
        assert noise.is_cptp(kraus, atol=1e-9)


@settings(max_examples=20, deadline=None)
@given(seed=seeds, length=st.integers(1, 12), E=st.floats(-1.9, 1.9))
def test_transmission_bounded_by_modes(seed: int, length: int, E: float) -> None:
    rng = np.random.default_rng(seed)
    c = systems.chain(length, potential=rng.uniform(-1, 1, length))
    T = transmission(c, E)
    assert -1e-10 <= T <= 1 + 1e-10
    # reciprocity in a time-reversal-invariant system
    assert abs(T - transmission(c, E, (1, 0))) < 1e-10


@settings(max_examples=20, deadline=None)
@given(seed=seeds, n=dims)
def test_ptrace_and_tensor_consistency(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    a, b = _rand_dm(n, rng), _rand_dm(2, rng)
    ab = mq.tensor(a, b)
    assert ab.ptrace(0).allclose(a, atol=1e-10)
    assert ab.ptrace(1).allclose(b, atol=1e-10)
    assert abs(ab.tr() - 1) < 1e-12
