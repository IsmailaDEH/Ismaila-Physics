"""pytest-benchmark entry points (``pytest benchmarks --benchmark-only``).

Each benchmark also asserts that mesoq and the reference package agree, so
a speed-up can never hide a wrong answer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from cases import mesolve_case, qpc_case, steadystate_case, wigner_case  # noqa: E402

pytest.importorskip("pytest_benchmark")

DYN = [10, 20, 40]
WIDTHS = [20, 40]


@pytest.mark.parametrize("N", DYN)
@pytest.mark.parametrize("impl", ["mesoq", "qutip"])
def test_mesolve(benchmark, N: int, impl: str) -> None:  # type: ignore[no-untyped-def]
    case = mesolve_case(N)
    if impl == "qutip" and case.reference is None:
        pytest.skip("QuTiP not installed")
    fn = case.ours if impl == "mesoq" else case.reference
    out = benchmark(fn)
    if case.reference is not None:
        assert np.allclose(out, case.reference(), atol=1e-4)


@pytest.mark.parametrize("N", DYN)
@pytest.mark.parametrize("impl", ["mesoq", "qutip"])
def test_steadystate(benchmark, N: int, impl: str) -> None:  # type: ignore[no-untyped-def]
    case = steadystate_case(N)
    if impl == "qutip" and case.reference is None:
        pytest.skip("QuTiP not installed")
    out = benchmark(case.ours if impl == "mesoq" else case.reference)
    if case.reference is not None:
        assert np.allclose(out, case.reference(), atol=1e-8)


@pytest.mark.parametrize("N", DYN)
@pytest.mark.parametrize("impl", ["mesoq", "qutip"])
def test_wigner(benchmark, N: int, impl: str) -> None:  # type: ignore[no-untyped-def]
    case = wigner_case(N)
    if impl == "qutip" and case.reference is None:
        pytest.skip("QuTiP not installed")
    out = benchmark(case.ours if impl == "mesoq" else case.reference)
    if case.reference is not None:
        assert np.allclose(out, case.reference(), atol=1e-10)


@pytest.mark.parametrize("W", WIDTHS)
@pytest.mark.parametrize("impl", ["mesoq", "kwant"])
def test_qpc(benchmark, W: int, impl: str) -> None:  # type: ignore[no-untyped-def]
    case = qpc_case(W)
    if impl == "kwant" and case.reference is None:
        pytest.skip("Kwant not installed")
    out = benchmark(case.ours if impl == "mesoq" else case.reference)
    if case.reference is not None:
        assert np.allclose(out, case.reference(), atol=1e-8)
