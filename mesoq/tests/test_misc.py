"""Analysis metrics, fitting, visualisation and QuTiP interoperability."""

from __future__ import annotations

import numpy as np
import pytest

import mesoq as mq
from mesoq import analysis
from mesoq.transport import systems

from .conftest import random_dm

# ------------------------------------------------------------------ metrics


def test_metrics(rng: np.random.Generator) -> None:
    a, b = mq.basis(2, 0), mq.basis(2, 1)
    plus = (a + b).unit()
    assert mq.fidelity(a, plus) == pytest.approx(1 / np.sqrt(2))
    assert mq.fidelity(mq.ket2dm(a), mq.ket2dm(plus)) == pytest.approx(1 / np.sqrt(2), abs=1e-7)
    rho = random_dm(3, rng)
    assert mq.fidelity(rho, rho) == pytest.approx(1.0, abs=1e-7)
    assert mq.trace_distance(a, b) == pytest.approx(1.0)
    assert mq.trace_distance(rho, rho) == pytest.approx(0.0, abs=1e-12)
    assert mq.purity(mq.maximally_mixed_dm(4)) == pytest.approx(0.25)
    assert mq.entropy_vn(mq.maximally_mixed_dm(4), base=2) == pytest.approx(2.0)
    assert mq.entropy_vn(a) == pytest.approx(0.0, abs=1e-12)
    bell = (mq.tensor(a, a) + mq.tensor(b, b)).unit()
    assert mq.concurrence(bell) == pytest.approx(1.0)
    assert mq.concurrence(mq.tensor(a, b)) == pytest.approx(0.0, abs=1e-8)
    with pytest.raises(ValueError):
        mq.concurrence(mq.basis(3, 0))


# ------------------------------------------------------------------ fitting


def test_fits_recover_parameters() -> None:
    t = np.linspace(0, 20, 200)
    y = 0.9 * np.exp(-t / 4.0) + 0.05
    r = analysis.fit_t1(t, y)
    assert r["tau"] == pytest.approx(4.0, rel=1e-6) and r.errors["tau"] < 1e-3
    yr = 0.5 * np.exp(-t / 6.0) * np.cos(2 * np.pi * 0.4 * t + 0.2) + 0.5
    rr = analysis.fit_damped_cosine(t, yr)
    assert rr["f"] == pytest.approx(0.4, rel=1e-4) and rr["tau"] == pytest.approx(6.0, rel=1e-4)
    rr2 = analysis.fit_damped_cosine(t, yr, freq_guess=0.41)
    assert rr2["tau"] == pytest.approx(6.0, rel=1e-4)
    ys = np.exp(-((t / 5.0) ** 2))
    rs = analysis.fit_stretched_exponential(t, ys)
    assert rs["beta"] == pytest.approx(2.0, rel=1e-3) and rs["tau"] == pytest.approx(5.0, rel=1e-3)


# ------------------------------------------------------------------ viz


def test_viz_smoke() -> None:
    import matplotlib.pyplot as plt

    from mesoq import viz

    ax = viz.plot_wigner(mq.bosonic.cat_state(15, 1.5), np.linspace(-3, 3, 31))
    assert ax.get_xlabel() == "$x$"
    t = np.linspace(0, 1, 5)
    ax2 = viz.plot_bloch_trajectory(t, t, t, t)
    assert len(ax2.lines) == 3
    _fig, ax3 = plt.subplots()
    viz.plot_conductance(t, t, ax=ax3, label="G", steps=[1, 2])
    assert ax3.get_legend() is not None
    viz.plot_wigner(mq.basis(3, 0), ax=ax3)
    plt.close("all")


def test_package_metadata() -> None:
    assert mq.__version__.count(".") == 2
    assert "mesolve" in mq.__all__
    assert systems.chain(2).n_sites == 2
