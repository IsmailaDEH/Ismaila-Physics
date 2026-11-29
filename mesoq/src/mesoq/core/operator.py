"""The :class:`Operator` class: an immutable quantum object.

An :class:`Operator` wraps a complex matrix (dense ``ndarray`` or CSR) together
with the subsystem dimensions of the space it acts on. Kets are column
vectors (shape ``(n, 1)``), bras are row vectors and density matrices are
ordinary square operators.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from typing import Any

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .._typing import SCALAR_TYPES, ComplexArray, Matrix, RealArray, as_complex
from . import backend as bk
from .space import DimsTuple, check_dims, default_dims, tensor_dims

__all__ = ["Operator", "expect", "ket2dm", "tensor"]


class Operator:
    """Immutable quantum object (operator, ket or bra) with subsystem dims.

    Parameters
    ----------
    data:
        Matrix elements. 1-D input is interpreted as a ket. Dense arrays and
        SciPy sparse matrices are accepted; sparse inputs are stored as CSR.
    dims:
        ``(row_dims, col_dims)``. Defaults to a single subsystem.

    Examples
    --------
    >>> import mesoq as mq
    >>> sx = mq.sigmax()
    >>> (sx @ sx).allclose(mq.qeye(2))
    True
    >>> mq.basis(2, 0).dag() @ mq.basis(2, 0)
    Operator(dims=((1,), (1,)), shape=(1, 1), dense)
    """

    __slots__ = ("_data", "_dims")
    __array_priority__ = 100.0

    def __init__(self, data: Any, dims: DimsTuple | None = None) -> None:
        if isinstance(data, Operator):
            mat: Matrix = data._data
            dims = data._dims if dims is None else dims
        else:
            mat = bk.as_matrix(data)
        self._data: Matrix = mat
        shape = (int(mat.shape[0]), int(mat.shape[1]))
        self._dims: DimsTuple = check_dims(dims, shape) if dims is not None else default_dims(shape)

    # ------------------------------------------------------------------ data
    @property
    def data(self) -> Matrix:
        """Underlying matrix (dense ndarray or CSR). Do not mutate it."""
        return self._data

    @property
    def dims(self) -> DimsTuple:
        """Subsystem dimensions ``(row_dims, col_dims)``."""
        return self._dims

    @property
    def shape(self) -> tuple[int, int]:
        """Matrix shape."""
        return (int(self._data.shape[0]), int(self._data.shape[1]))

    @property
    def issparse(self) -> bool:
        """Whether the data is stored as a sparse matrix."""
        return bk.is_sparse(self._data)

    @property
    def isket(self) -> bool:
        """``True`` for column vectors."""
        return self.shape[1] == 1 and self.shape[0] > 1

    @property
    def isbra(self) -> bool:
        """``True`` for row vectors."""
        return self.shape[0] == 1 and self.shape[1] > 1

    @property
    def isoper(self) -> bool:
        """``True`` for square operators."""
        return self.shape[0] == self.shape[1]

    @property
    def isherm(self) -> bool:
        """``True`` if the operator is Hermitian (to 1e-10)."""
        return self.isoper and bk.allclose(self._data, self._data.conj().T)

    def full(self) -> ComplexArray:
        """Dense copy of the matrix."""
        return bk.to_dense(self._data).copy()

    def to_dense(self) -> Operator:
        """Same object with dense storage."""
        return Operator(bk.to_dense(self._data), self._dims)

    def to_sparse(self) -> Operator:
        """Same object with CSR storage."""
        return Operator(bk.to_sparse(self._data), self._dims)

    def __repr__(self) -> str:
        kind = "sparse" if self.issparse else "dense"
        return f"Operator(dims={self._dims}, shape={self.shape}, {kind})"

    def _repr_latex_(self) -> str:  # pragma: no cover - notebook display only
        m = self.full()
        if max(m.shape) > 8:
            return f"$\\text{{{self!r}}}$"
        rows = [
            " & ".join(f"{z.real:.3g}{z.imag:+.3g}i" if abs(z.imag) > 1e-12 else f"{z.real:.3g}" for z in row)
            for row in m
        ]
        return "$\\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}$"

    # ------------------------------------------------------------ algebra
    def _check_same(self, other: Operator) -> None:
        if self.shape != other.shape:
            raise ValueError(f"shape mismatch: {self.shape} vs {other.shape}")

    def __add__(self, other: Any) -> Operator:
        if isinstance(other, Operator):
            self._check_same(other)
            if self.issparse != other.issparse:
                return Operator(bk.to_dense(self._data) + bk.to_dense(other._data), self._dims)
            return Operator(self._data + other._data, self._dims)
        if isinstance(other, SCALAR_TYPES):
            if other == 0:
                return self
            if not self.isoper:
                raise TypeError("can only add a scalar to a square operator")
            eye = bk.identity(self.shape[0], sparse=self.issparse)
            return Operator(self._data + as_complex(other) * eye, self._dims)
        return NotImplemented

    __radd__ = __add__

    def __neg__(self) -> Operator:
        return Operator(-self._data, self._dims)

    def __sub__(self, other: Any) -> Operator:
        return self + (-other)

    def __rsub__(self, other: Any) -> Operator:
        return (-self) + other

    def __mul__(self, other: Any) -> Operator:
        if isinstance(other, SCALAR_TYPES):
            return Operator(as_complex(other) * self._data, self._dims)
        if isinstance(other, Operator):
            return self @ other
        return NotImplemented

    def __rmul__(self, other: Any) -> Operator:
        if isinstance(other, SCALAR_TYPES):
            return Operator(as_complex(other) * self._data, self._dims)
        return NotImplemented

    def __truediv__(self, other: Any) -> Operator:
        if isinstance(other, SCALAR_TYPES):
            return Operator(self._data / as_complex(other), self._dims)
        return NotImplemented

    def __matmul__(self, other: Any) -> Operator:
        if not isinstance(other, Operator):
            return NotImplemented
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"cannot multiply shapes {self.shape} and {other.shape}")
        prod = self._data @ other._data
        if sp.issparse(prod):
            prod = bk.simplify(sp.csr_matrix(prod))
        return Operator(prod, (self._dims[0], other._dims[1]))

    def __pow__(self, n: int) -> Operator:
        if not self.isoper:
            raise TypeError("only square operators can be raised to a power")
        if int(n) != n or n < 0:
            raise ValueError("exponent must be a non-negative integer")
        result = Operator(bk.identity(self.shape[0], sparse=self.issparse), self._dims)
        base = self
        k = int(n)
        while k:
            if k & 1:
                result = result @ base
            base = base @ base
            k >>= 1
        return result

    # -------------------------------------------------------- operations
    def dag(self) -> Operator:
        """Hermitian conjugate."""
        return Operator(self._data.conj().T, (self._dims[1], self._dims[0]))

    def conj(self) -> Operator:
        """Complex conjugate (element-wise)."""
        return Operator(self._data.conj(), self._dims)

    def trans(self) -> Operator:
        """Transpose."""
        return Operator(self._data.T, (self._dims[1], self._dims[0]))

    def tr(self) -> complex:
        """Trace."""
        if not self.isoper:
            raise TypeError("trace is only defined for square operators")
        return complex(self._data.diagonal().sum())

    def diag(self) -> ComplexArray:
        """Diagonal elements."""
        return np.asarray(self._data.diagonal(), dtype=complex)

    def norm(self) -> float:
        """Euclidean norm for kets/bras, trace norm for operators."""
        if self.isket or self.isbra:
            return float(np.linalg.norm(bk.to_dense(self._data)))
        return float(np.sum(la.svdvals(bk.to_dense(self._data))))

    def unit(self) -> Operator:
        """Normalised copy (unit norm for vectors, unit trace for operators)."""
        if self.isket or self.isbra:
            return self / self.norm()
        return self / self.tr()

    def expm(self) -> Operator:
        """Matrix exponential."""
        if not self.isoper:
            raise TypeError("expm requires a square operator")
        if self.issparse and self.shape[0] > bk.DENSE_THRESHOLD:
            return Operator(sp.csr_matrix(spla.expm(sp.csc_matrix(self._data))), self._dims)
        return Operator(la.expm(bk.to_dense(self._data)), self._dims)

    def sqrtm(self) -> Operator:
        """Principal matrix square root (dense)."""
        return Operator(la.sqrtm(bk.to_dense(self._data)), self._dims)

    def eigenenergies(self) -> RealArray:
        """Sorted eigenvalues of a Hermitian operator."""
        return np.asarray(la.eigvalsh(bk.to_dense(self._data)), dtype=float)

    def eigenstates(self) -> tuple[RealArray, list[Operator]]:
        """Eigenvalues and eigenkets of a Hermitian operator, sorted ascending."""
        vals, vecs = la.eigh(bk.to_dense(self._data))
        ket_dims: DimsTuple = (self._dims[0], (1,))
        return np.asarray(vals, dtype=float), [Operator(vecs[:, k], ket_dims) for k in range(len(vals))]

    def groundstate(self) -> tuple[float, Operator]:
        """Lowest eigenvalue and eigenvector."""
        vals, kets = self.eigenstates()
        return float(vals[0]), kets[0]

    def overlap(self, other: Operator) -> complex:
        r"""Inner product :math:`\langle a|b\rangle` for kets, :math:`\mathrm{Tr}(A^\dagger B)` otherwise."""
        a = bk.to_dense(self._data)
        b = bk.to_dense(other._data)
        return complex(np.vdot(a, b))

    def matrix_element(self, bra: Operator, ket: Operator) -> complex:
        r""":math:`\langle\phi|A|\psi\rangle` (the bra may be given as a ket)."""
        left = bra.dag() if bra.isket else bra
        return complex((left @ self @ ket).full()[0, 0])

    def proj(self) -> Operator:
        r"""Projector :math:`|\psi\rangle\langle\psi|` of a ket."""
        if not self.isket:
            raise TypeError("proj requires a ket")
        return self @ self.dag()

    def ptrace(self, keep: int | Sequence[int]) -> Operator:
        """Partial trace keeping the subsystems with indices ``keep``.

        Examples
        --------
        >>> import mesoq as mq
        >>> bell = (mq.tensor(mq.basis(2, 0), mq.basis(2, 0))
        ...         + mq.tensor(mq.basis(2, 1), mq.basis(2, 1))).unit()
        >>> bell.ptrace(0).allclose(mq.qeye(2) / 2)
        True
        """
        sel = [keep] if isinstance(keep, int) else list(keep)
        rho = ket2dm(self) if self.isket else self
        sub = rho._dims[0]
        n = len(sub)
        if any(k < 0 or k >= n for k in sel):
            raise ValueError(f"subsystem index out of range for dims {sub}")
        sel = sorted(set(sel))
        traced = [k for k in range(n) if k not in sel]
        t = bk.to_dense(rho._data).reshape(sub + sub)
        # Trace out subsystems from the last one to keep axis bookkeeping simple.
        nsub = n
        for k in sorted(traced, reverse=True):
            t = np.trace(t, axis1=k, axis2=k + nsub)
            nsub -= 1
        kept = tuple(sub[k] for k in sel)
        size = int(np.prod(kept))
        return Operator(t.reshape(size, size), (kept, kept))

    def permute(self, order: Sequence[int]) -> Operator:
        """Reorder the subsystems of an operator or ket."""
        order = list(order)
        sub = self._dims[0]
        if sorted(order) != list(range(len(sub))):
            raise ValueError("order must be a permutation of the subsystems")
        new = tuple(sub[k] for k in order)
        m = bk.to_dense(self._data)
        if self.isket:
            v = m.reshape(sub).transpose(order).reshape(-1, 1)
            return Operator(v, (new, (1,)))
        n = len(sub)
        t = m.reshape(sub + sub).transpose(order + [k + n for k in order])
        size = m.shape[0]
        return Operator(t.reshape(size, size), (new, new))

    def allclose(self, other: Operator, atol: float = 1e-10) -> bool:
        """Element-wise closeness with another :class:`Operator`."""
        return bk.allclose(self._data, other._data, atol=atol)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Operator):
            return NotImplemented
        return self._dims == other._dims and self.allclose(other, atol=1e-12)

    __hash__ = None  # type: ignore[assignment]


def tensor(*ops: Operator | Sequence[Operator]) -> Operator:
    """Tensor (Kronecker) product of operators or states.

    Accepts either several arguments or a single list.

    Examples
    --------
    >>> import mesoq as mq
    >>> mq.tensor(mq.sigmaz(), mq.qeye(3)).dims
    ((2, 3), (2, 3))
    """
    flat: list[Operator] = []
    for o in ops:
        if isinstance(o, Operator):
            flat.append(o)
        else:
            flat.extend(o)
    if not flat:
        raise ValueError("tensor requires at least one operand")

    def _pair(a: Operator, b: Operator) -> Operator:
        return Operator(bk.kron(a.data, b.data), tensor_dims(a.dims, b.dims))

    return reduce(_pair, flat)


def ket2dm(psi: Operator) -> Operator:
    r"""Density matrix :math:`|\psi\rangle\langle\psi|` of a ket (operators are returned unchanged)."""
    if psi.isket:
        return psi @ psi.dag()
    if psi.isoper:
        return psi
    raise TypeError("ket2dm expects a ket or an operator")


def expect(op: Operator, state: Operator) -> complex | float:
    """Expectation value of ``op`` in a ket or density matrix.

    Returns a ``float`` when ``op`` is Hermitian.

    Examples
    --------
    >>> import mesoq as mq
    >>> mq.expect(mq.sigmaz(), mq.basis(2, 0))
    1.0
    """
    if state.isket:
        val = complex((state.dag() @ op @ state).full()[0, 0])
    else:
        a = op.data
        b = state.data
        if sp.issparse(a) or sp.issparse(b):
            val = complex(bk.to_sparse(a).multiply(bk.to_sparse(b).T).sum())
        else:
            val = complex(np.einsum("ij,ji->", a, b))
    return float(val.real) if op.isherm else val
