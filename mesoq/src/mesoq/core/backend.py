"""Dense/sparse array helpers shared by the whole package.

The v1 backend is NumPy + SciPy. Every numerical kernel goes through the
small set of helpers defined here so that an alternative backend (JAX is
planned for v2) only has to re-implement this module.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import scipy.sparse as sp

from .._typing import ComplexArray, Matrix

#: Matrices with at most this many rows are converted to dense storage by
#: operations whose result is usually dense (``expm``, ``inv``...).
DENSE_THRESHOLD: int = 64

#: Sparse results whose fill fraction exceeds this value are densified.
FILL_THRESHOLD: float = 0.3


def is_sparse(a: Any) -> bool:
    """Return ``True`` if ``a`` is a SciPy sparse matrix or array."""
    return bool(sp.issparse(a))


def to_dense(a: Matrix) -> ComplexArray:
    """Return ``a`` as a dense complex :class:`numpy.ndarray`."""
    if sp.issparse(a):
        return np.asarray(cast(Any, a).toarray(), dtype=np.complex128)
    return np.asarray(a, dtype=np.complex128)


def to_sparse(a: Matrix) -> sp.csr_matrix:
    """Return ``a`` as a complex CSR matrix."""
    if sp.issparse(a):
        return sp.csr_matrix(a, dtype=complex)
    return sp.csr_matrix(np.asarray(a, dtype=complex))


def as_matrix(a: Any) -> Matrix:
    """Normalise ``a`` to either a 2-D complex ndarray or a CSR matrix."""
    if sp.issparse(a):
        return to_sparse(a)
    arr = np.asarray(a, dtype=complex)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"expected a 1-D or 2-D array, got ndim={arr.ndim}")
    return arr


def simplify(a: Matrix) -> Matrix:
    """Densify sparse matrices that are small or nearly full."""
    if sp.issparse(a):
        n = max(a.shape)
        size = a.shape[0] * a.shape[1]
        nnz = int(cast(Any, a).nnz)
        if n <= 4 or (size and nnz / size > FILL_THRESHOLD and n <= DENSE_THRESHOLD):
            return to_dense(a)
        return a
    return a


def kron(a: Matrix, b: Matrix) -> Matrix:
    """Kronecker product preserving sparsity when either factor is sparse."""
    if sp.issparse(a) or sp.issparse(b):
        return sp.kron(to_sparse(a), to_sparse(b), format="csr")
    return np.kron(a, b)


def identity(n: int, sparse: bool = True) -> Matrix:
    """Identity matrix of size ``n``."""
    if sparse:
        return sp.identity(n, dtype=complex, format="csr")
    return np.eye(n, dtype=complex)


def allclose(a: Matrix, b: Matrix, atol: float = 1e-10) -> bool:
    """Element-wise closeness test that works for dense and sparse inputs."""
    if a.shape != b.shape:
        return False
    if sp.issparse(a) or sp.issparse(b):
        diff = to_sparse(a) - to_sparse(b)
        return bool(diff.nnz == 0 or np.max(np.abs(diff.data)) <= atol)
    return bool(np.allclose(a, b, atol=atol, rtol=0.0))
