r"""Superoperators acting on density matrices.

Density matrices are vectorised by **column stacking**,
:math:`\mathrm{vec}(A X B) = (B^T \otimes A)\,\mathrm{vec}(X)`, so that

* ``spre(A)``  represents :math:`X \mapsto A X`  as :math:`I \otimes A`,
* ``spost(B)`` represents :math:`X \mapsto X B`  as :math:`B^T \otimes I`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp

from .._typing import SCALAR_TYPES, ComplexArray, Matrix, as_complex
from . import backend as bk
from .operator import Operator
from .space import DimsTuple

__all__ = [
    "SuperOperator",
    "dissipator",
    "liouvillian",
    "operator_to_vector",
    "spost",
    "spre",
    "sprepost",
    "vector_to_operator",
]


class SuperOperator:
    r"""Linear map on operators, stored as an :math:`N^2\times N^2` matrix.

    Parameters
    ----------
    data:
        Matrix in the column-stacking convention.
    dims:
        Dims of the operators it acts on.
    """

    __slots__ = ("_data", "_dims")

    def __init__(self, data: Any, dims: DimsTuple) -> None:
        mat = bk.as_matrix(data)
        n = int(np.prod(dims[0]))
        if mat.shape != (n * n, n * n):
            raise ValueError(f"superoperator shape {mat.shape} incompatible with dims {dims}")
        self._data: Matrix = mat
        self._dims = dims

    @property
    def data(self) -> Matrix:
        r"""Underlying :math:`N^2\times N^2` matrix."""
        return self._data

    @property
    def dims(self) -> DimsTuple:
        """Dims of the operators acted upon."""
        return self._dims

    @property
    def shape(self) -> tuple[int, int]:
        """Matrix shape."""
        return (int(self._data.shape[0]), int(self._data.shape[1]))

    @property
    def issparse(self) -> bool:
        """Whether the data is sparse."""
        return bk.is_sparse(self._data)

    def full(self) -> ComplexArray:
        """Dense copy of the matrix."""
        return bk.to_dense(self._data).copy()

    def __repr__(self) -> str:
        return f"SuperOperator(dims={self._dims}, shape={self.shape})"

    def __add__(self, other: Any) -> SuperOperator:
        if isinstance(other, SuperOperator):
            if self.shape != other.shape:
                raise ValueError("shape mismatch")
            a, b = self._data, other._data
            if bk.is_sparse(a) != bk.is_sparse(b):
                return SuperOperator(bk.to_dense(a) + bk.to_dense(b), self._dims)
            return SuperOperator(a + b, self._dims)
        if isinstance(other, SCALAR_TYPES) and other == 0:
            return self
        return NotImplemented

    __radd__ = __add__

    def __neg__(self) -> SuperOperator:
        return SuperOperator(-self._data, self._dims)

    def __sub__(self, other: Any) -> SuperOperator:
        return self + (-other)

    def __mul__(self, other: Any) -> SuperOperator:
        if isinstance(other, SCALAR_TYPES):
            return SuperOperator(as_complex(other) * self._data, self._dims)
        return NotImplemented

    __rmul__ = __mul__

    def __matmul__(self, other: Any) -> Any:
        if isinstance(other, SuperOperator):
            return SuperOperator(self._data @ other._data, self._dims)
        if isinstance(other, Operator):
            vec = self._data @ operator_to_vector(other)
            return vector_to_operator(np.asarray(vec).ravel(), other.dims)
        return NotImplemented

    def eigenvalues(self) -> ComplexArray:
        """All eigenvalues (dense diagonalisation), sorted by decreasing real part."""
        vals = np.linalg.eigvals(bk.to_dense(self._data))
        return vals[np.argsort(-vals.real)]


def operator_to_vector(op: Operator) -> ComplexArray:
    r"""Column-stacked vector :math:`\mathrm{vec}(A)`."""
    return bk.to_dense(op.data).reshape(-1, order="F")


def vector_to_operator(vec: ComplexArray, dims: DimsTuple | None = None) -> Operator:
    """Inverse of :func:`operator_to_vector`."""
    vec = np.asarray(vec, dtype=complex).ravel()
    n = round(np.sqrt(vec.size))
    if n * n != vec.size:
        raise ValueError("vector length is not a perfect square")
    return Operator(vec.reshape(n, n, order="F"), dims)


def _sp(op: Operator) -> sp.csr_matrix:
    return bk.to_sparse(op.data)


def spre(a: Operator) -> SuperOperator:
    r"""Left multiplication :math:`X \mapsto AX`."""
    n = a.shape[0]
    return SuperOperator(sp.kron(sp.identity(n, format="csr"), _sp(a), format="csr"), a.dims)


def spost(b: Operator) -> SuperOperator:
    r"""Right multiplication :math:`X \mapsto XB`."""
    n = b.shape[0]
    return SuperOperator(sp.kron(_sp(b).T, sp.identity(n, format="csr"), format="csr"), b.dims)


def sprepost(a: Operator, b: Operator) -> SuperOperator:
    r"""Two-sided multiplication :math:`X \mapsto AXB`."""
    return SuperOperator(sp.kron(_sp(b).T, _sp(a), format="csr"), a.dims)


def dissipator(c: Operator) -> SuperOperator:
    r"""Lindblad dissipator :math:`\mathcal D[c]\rho = c\rho c^\dagger - \tfrac12\{c^\dagger c, \rho\}`."""
    cd = c.dag()
    cdc = cd @ c
    return sprepost(c, cd) - 0.5 * spre(cdc) - 0.5 * spost(cdc)


def liouvillian(
    H: Operator | None,
    c_ops: Iterable[Operator] | Sequence[Operator] = (),
) -> SuperOperator:
    r"""Lindblad generator :math:`\mathcal L\rho = -i[H,\rho] + \sum_k \mathcal D[c_k]\rho`.

    Examples
    --------
    >>> import mesoq as mq
    >>> L = mq.liouvillian(mq.sigmaz(), [mq.sigmam()])
    >>> L.shape
    (4, 4)
    """
    c_list = list(c_ops)
    if H is None and not c_list:
        raise ValueError("need a Hamiltonian or at least one collapse operator")
    ref = H if H is not None else c_list[0]
    n = ref.shape[0]
    total: SuperOperator = SuperOperator(sp.csr_matrix((n * n, n * n), dtype=complex), ref.dims)
    if H is not None:
        total = total + (-1j) * (spre(H) - spost(H))
    for c in c_list:
        total = total + dissipator(c)
    return total
