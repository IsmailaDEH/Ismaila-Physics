"""Shared fixtures."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import mesoq as mq

TIGHT = mq.SolverOptions(rtol=1e-9, atol=1e-11)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def tight() -> mq.SolverOptions:
    return TIGHT


def random_dm(n: int, rng: np.random.Generator) -> mq.Operator:
    m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    rho = m @ m.conj().T
    return mq.Operator(rho / np.trace(rho))


def random_herm(n: int, rng: np.random.Generator) -> mq.Operator:
    m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return mq.Operator((m + m.conj().T) / 2)
