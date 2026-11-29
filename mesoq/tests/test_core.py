"""Operators, states, spaces, superoperators and time dependence."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import mesoq as mq
from mesoq.core import backend as bk
from mesoq.core.space import check_dims, tensor_dims

from .conftest import random_dm, random_herm

# ------------------------------------------------------------------ spaces


def test_hilbert_space() -> None:
    s = mq.HilbertSpace((2, 3))
    assert s.size == 6 and s.n_subsystems == 2
    assert (s * mq.FockSpace(4)).dims == (2, 3, 4)
    assert mq.SpinSpace(1.5).size == 4
    with pytest.raises(ValueError):
        mq.HilbertSpace((0,))
    with pytest.raises(ValueError):
        mq.SpinSpace(0.3)


def test_dims_helpers() -> None:
    assert check_dims(((2, 2), (4,)), (4, 4)) == ((2, 2), (4,))
    with pytest.raises(ValueError):
        check_dims(((3,), (4,)), (4, 4))
    with pytest.raises(ValueError):
        check_dims(((4,),), (4, 4))  # type: ignore[arg-type]
    assert tensor_dims(((2,), (1,)), ((3,), (1,))) == ((2, 3), (1,))
    assert tensor_dims(((1,), (2,)), ((1,), (3,))) == ((1,), (2, 3))


# ------------------------------------------------------------------ backend


def test_backend_helpers() -> None:
    a = np.arange(4.0).reshape(2, 2)
    s = bk.to_sparse(a)
    assert bk.is_sparse(s) and not bk.is_sparse(a)
    assert bk.allclose(s, a)
    assert not bk.allclose(s, np.zeros((3, 3)))
    assert bk.as_matrix(3.0).shape == (1, 1)
    assert bk.as_matrix([1, 2]).shape == (2, 1)
    with pytest.raises(ValueError):
        bk.as_matrix(np.zeros((2, 2, 2)))
    big = sp.random(100, 100, density=0.01, format="csr", random_state=0)
    assert bk.is_sparse(bk.simplify(bk.to_sparse(big)))
    assert not bk.is_sparse(bk.simplify(bk.to_sparse(np.ones((3, 3)))))
    assert bk.is_sparse(bk.kron(s, a))
    assert not bk.is_sparse(bk.kron(a, a))
    assert bk.identity(3, sparse=False).shape == (3, 3)
    assert bk.allclose(sp.csr_matrix((2, 2)), sp.csr_matrix((2, 2)))


# ------------------------------------------------------------------ operator


def test_pauli_algebra() -> None:
    sx, sy, sz = mq.sigmax(), mq.sigmay(), mq.sigmaz()
    assert (sx @ sy).allclose(1j * sz)
    assert (sx @ sx).allclose(mq.qeye(2))
    assert (mq.sigmap() + mq.sigmam()).allclose(sx)
    assert sx.isherm and not mq.sigmap().isherm
    assert sx == mq.sigmax()
    assert sx.__eq__(3) is NotImplemented


def test_operator_arithmetic() -> None:
    a = mq.destroy(4)
    n = mq.num(4)
    assert (a.dag() @ a).allclose(n)
    assert (2 * n / 2).allclose(n)
    assert (n * 2).allclose(2 * n)
    assert (n + 1).allclose(n + mq.qeye(4))
    assert (1 + n).allclose(n + mq.qeye(4))
    assert (n - 1).allclose(n - mq.qeye(4))
    assert (1 - n).allclose(mq.qeye(4) - n)
    assert (n + 0) is n
    assert (-n).allclose(-1 * n)
    assert (n * n).allclose(n @ n)
    assert (n**3).allclose(n @ n @ n)
    assert (n**0).allclose(mq.qeye(4))
    dense_plus_sparse = n.to_dense() + mq.qeye(4)
    assert not dense_plus_sparse.issparse
    with pytest.raises(ValueError):
        n + mq.num(3)
    with pytest.raises(ValueError):
        n @ mq.num(3)
    with pytest.raises(TypeError):
        mq.basis(3, 0) + 1
    with pytest.raises(TypeError):
        mq.basis(3, 0) ** 2
    with pytest.raises(ValueError):
        n**-1
    assert n.__add__("x") is NotImplemented
    assert n.__mul__("x") is NotImplemented
    assert n.__rmul__("x") is NotImplemented
    assert n.__truediv__("x") is NotImplemented
    assert n.__matmul__(3) is NotImplemented


def test_operator_properties_and_conversions() -> None:
    k = mq.basis(3, 1)
    assert k.isket and not k.isbra and not k.isoper
    assert k.dag().isbra
    assert k.proj().isoper
    n = mq.num(3)
    assert n.issparse and not n.to_dense().issparse and n.to_dense().to_sparse().issparse
    assert np.allclose(n.full(), np.diag([0, 1, 2]))
    assert "sparse" in repr(n) and "dense" in repr(n.to_dense())
    assert np.allclose(n.diag(), [0, 1, 2])
    assert n.tr() == pytest.approx(3)
    assert mq.Operator(n).allclose(n)
    with pytest.raises(TypeError):
        k.tr()
    with pytest.raises(TypeError):
        n.proj()


def test_operator_linear_algebra(rng: np.random.Generator) -> None:
    H = random_herm(4, rng)
    vals, _kets = H.eigenstates()
    assert np.allclose(vals, H.eigenenergies())
    e0, g = H.groundstate()
    assert e0 == pytest.approx(vals[0])
    assert H.matrix_element(g, g) == pytest.approx(e0)
    assert H.matrix_element(g.dag(), g) == pytest.approx(e0)
    U = (-1j * H).expm()
    assert (U @ U.dag()).allclose(mq.qeye(4), atol=1e-10)
    rho = random_dm(4, rng)
    assert (rho.sqrtm() @ rho.sqrtm()).allclose(rho, atol=1e-8)
    assert rho.norm() == pytest.approx(1.0)
    assert mq.basis(4, 2).norm() == pytest.approx(1.0)
    assert (3 * rho).unit().tr() == pytest.approx(1.0)
    assert (3 * mq.basis(4, 0)).unit().norm() == pytest.approx(1.0)
    assert rho.conj().allclose(rho.trans())
    big = mq.num(80)
    assert big.expm().issparse
    with pytest.raises(TypeError):
        mq.basis(3, 0).expm()
    assert mq.basis(2, 0).overlap(mq.basis(2, 0)) == pytest.approx(1.0)


def test_tensor_ptrace_permute() -> None:
    a = mq.tensor(mq.sigmaz(), mq.qeye(3))
    assert a.dims == ((2, 3), (2, 3))
    assert mq.tensor([mq.sigmax(), mq.sigmay()]).shape == (4, 4)
    with pytest.raises(ValueError):
        mq.tensor()
    psi = mq.tensor(mq.basis(2, 0), mq.basis(3, 2), mq.basis(2, 1))
    assert psi.dims == ((2, 3, 2), (1,))
    assert psi.ptrace(1).allclose(mq.fock_dm(3, 2))
    assert psi.ptrace([0, 2]).allclose(mq.tensor(mq.fock_dm(2, 0), mq.fock_dm(2, 1)))
    with pytest.raises(ValueError):
        psi.ptrace(5)
    perm = psi.permute([2, 0, 1])
    assert perm.dims == ((2, 2, 3), (1,))
    assert perm.allclose(mq.tensor(mq.basis(2, 1), mq.basis(2, 0), mq.basis(3, 2)))
    op = mq.tensor(mq.sigmax(), mq.num(3))
    assert op.permute([1, 0]).allclose(mq.tensor(mq.num(3), mq.sigmax()))
    with pytest.raises(ValueError):
        op.permute([0, 0])


def test_expect_variants(rng: np.random.Generator) -> None:
    rho = random_dm(3, rng)
    H = random_herm(3, rng)
    ref = np.trace(H.full() @ rho.full()).real
    assert mq.expect(H, rho) == pytest.approx(ref)
    assert mq.expect(H.to_sparse(), rho) == pytest.approx(ref)
    val = mq.expect(mq.destroy(3), mq.coherent(3, 0.2))
    assert isinstance(val, complex)
    with pytest.raises(TypeError):
        mq.ket2dm(mq.basis(3, 0).dag())


# ------------------------------------------------------------------ library & states


def test_library_operators() -> None:
    n = 6
    a = mq.destroy(n)
    comm = (a @ a.dag() - a.dag() @ a).full()
    assert np.allclose(np.diag(comm)[:-1], 1.0)
    assert mq.create(n).allclose(a.dag())
    x, p = mq.position(n), mq.momentum(n)
    assert x.isherm and p.isherm
    assert np.allclose(mq.parity(n).diag(), [1, -1, 1, -1, 1, -1])
    assert mq.charge(2).shape == (5, 5)
    assert mq.qzero(3).full().sum() == 0
    with pytest.raises(ValueError):
        mq.destroy(0)
    assert mq.num(3, offset=2).diag()[0] == 2
    S = mq.squeeze(30, 0.3)
    assert (S @ S.dag()).allclose(mq.qeye(30), atol=1e-8)


def test_spin_matrices() -> None:
    for j in (0.5, 1.0, 1.5):
        jx, jy, jz = (mq.jmat(j, w) for w in "xyz")
        assert (jx @ jy - jy @ jx).allclose(1j * jz)
        casimir = jx @ jx + jy @ jy + jz @ jz
        assert casimir.allclose(j * (j + 1) * mq.qeye(int(2 * j + 1)))
        assert (mq.jmat(j, "+") + mq.jmat(j, "-")).allclose(2 * jx)
    with pytest.raises(ValueError):
        mq.jmat(0.3, "x")
    with pytest.raises(ValueError):
        mq.jmat(1, "q")


def test_states() -> None:
    assert mq.basis([2, 3], [1, 2]).dims == ((2, 3), (1,))
    assert mq.basis([2, 2], 0).shape == (4, 1)
    with pytest.raises(ValueError):
        mq.basis(2, 3)
    with pytest.raises(TypeError):
        mq.basis(2, [0])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mq.basis([2, 2], [0])
    a = mq.destroy(40)
    coh = mq.coherent(40, 1.5 + 0.5j)
    assert mq.expect(a, coh) == pytest.approx(1.5 + 0.5j, abs=1e-8)
    an = mq.coherent(40, 1.5 + 0.5j, method="analytic")
    assert abs(an.overlap(coh)) == pytest.approx(1.0, abs=1e-8)
    assert mq.coherent(5, 0.0, method="analytic").allclose(mq.basis(5, 0))
    with pytest.raises(ValueError):
        mq.coherent(5, 1.0, method="nope")
    assert mq.coherent_dm(10, 0.5).tr() == pytest.approx(1.0)
    th = mq.thermal_dm(60, 0.7)
    assert mq.expect(mq.num(60), th) == pytest.approx(0.7, rel=1e-6)
    assert mq.thermal_dm(5, 0).allclose(mq.fock_dm(5, 0))
    with pytest.raises(ValueError):
        mq.thermal_dm(5, -1)
    assert mq.maximally_mixed_dm(4).tr() == pytest.approx(1.0)


# ------------------------------------------------------------------ superoperators


def test_vectorisation_identities(rng: np.random.Generator) -> None:
    A, B, X = (random_herm(3, rng) for _ in range(3))
    assert (mq.spre(A) @ X).allclose(A @ X)
    assert (mq.spost(B) @ X).allclose(X @ B)
    assert (mq.sprepost(A, B) @ X).allclose(A @ X @ B)
    v = mq.operator_to_vector(X)
    assert mq.vector_to_operator(v).allclose(X)
    with pytest.raises(ValueError):
        mq.vector_to_operator(np.ones(5))


def test_liouvillian_trace_preserving(rng: np.random.Generator) -> None:
    H = random_herm(3, rng)
    c = [mq.destroy(3), 0.3 * mq.num(3)]
    L = mq.liouvillian(H, c)
    rho = random_dm(3, rng)
    assert (L @ rho).tr() == pytest.approx(0.0, abs=1e-12)
    assert np.max(L.eigenvalues().real) == pytest.approx(0.0, abs=1e-10)
    assert mq.liouvillian(None, c).shape == (9, 9)
    with pytest.raises(ValueError):
        mq.liouvillian(None, [])
    L2 = (L + L) - L
    assert np.allclose(L2.full(), L.full())
    assert (L + 0) is L
    assert np.allclose((2 * L).full(), (L * 2).full())
    assert np.allclose((L @ L).full(), L.full() @ L.full())
    assert "SuperOperator" in repr(L) and L.issparse
    dense = mq.SuperOperator(L.full(), L.dims)
    assert np.allclose((dense + L).full(), 2 * L.full())
    assert L.__add__("x") is NotImplemented
    assert L.__mul__("x") is NotImplemented
    assert L.__matmul__(3) is NotImplemented
    with pytest.raises(ValueError):
        L + mq.liouvillian(mq.num(2))
    with pytest.raises(ValueError):
        mq.SuperOperator(np.eye(3), ((3,), (3,)))
    assert mq.dissipator(mq.destroy(3)).shape == (9, 9)


# ------------------------------------------------------------------ time dependence


def test_time_dependent_operator() -> None:
    H = mq.TimeDependentOperator(mq.sigmaz(), [(mq.sigmax(), np.cos)])
    assert H(0.0).allclose(mq.sigmaz() + mq.sigmax())
    assert not H.is_constant and "n_terms=1" in repr(H)
    assert mq.core.as_time_dependent(H) is H
    H2 = mq.core.as_time_dependent([mq.sigmaz(), mq.sigmaz(), (mq.sigmax(), np.sin)])
    assert H2.constant is not None and H2.constant.allclose(2 * mq.sigmaz())
    only_td = mq.TimeDependentOperator(None, [(mq.sigmax(), np.cos)])
    assert only_td(0.0).allclose(mq.sigmax())
    assert only_td.reference.shape == (2, 2)
    assert mq.core.as_time_dependent(mq.sigmaz()).is_constant
    with pytest.raises(ValueError):
        mq.TimeDependentOperator()
    with pytest.raises(TypeError):
        mq.TimeDependentOperator(mq.sigmaz(), [(mq.sigmax(), 3.0)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        mq.TimeDependentOperator(mq.sigmaz(), [(mq.num(3), np.cos)])
    with pytest.raises(TypeError):
        mq.core.as_time_dependent([3.0])
