"""Hilbert-space bookkeeping: subsystem dimensions of composite systems.

A ``Dims`` object is a pair ``(rows, cols)`` of tuples of subsystem
dimensions, e.g. ``((2, 10), (2, 10))`` for an operator acting on a qubit
tensored with a 10-level oscillator, ``((2, 10), (1,))`` for a ket on the
same space and ``((1,), (2, 10))`` for a bra.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

DimsTuple = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class HilbertSpace:
    """A (possibly composite) Hilbert space described by subsystem dimensions.

    Parameters
    ----------
    dims:
        Dimension of every subsystem, in tensor-product order.

    Examples
    --------
    >>> HilbertSpace((2, 10)).size
    20
    >>> (HilbertSpace((2,)) * HilbertSpace((3,))).dims
    (2, 3)
    """

    dims: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.dims or any(int(d) < 1 for d in self.dims):
            raise ValueError(f"invalid subsystem dimensions: {self.dims!r}")
        object.__setattr__(self, "dims", tuple(int(d) for d in self.dims))

    @property
    def size(self) -> int:
        """Total dimension of the space."""
        return prod(self.dims)

    @property
    def n_subsystems(self) -> int:
        """Number of tensor factors."""
        return len(self.dims)

    def __mul__(self, other: HilbertSpace) -> HilbertSpace:
        return HilbertSpace(self.dims + other.dims)


def FockSpace(n_levels: int) -> HilbertSpace:
    """Truncated bosonic Fock space with ``n_levels`` number states."""
    return HilbertSpace((n_levels,))


def SpinSpace(spin: float) -> HilbertSpace:
    r"""Space of a spin :math:`s` (dimension :math:`2s+1`)."""
    two_s = round(2 * spin)
    if two_s < 1 or abs(2 * spin - two_s) > 1e-12:
        raise ValueError("spin must be a positive multiple of 1/2")
    return HilbertSpace((two_s + 1,))


def default_dims(shape: tuple[int, int]) -> DimsTuple:
    """Dims for a matrix of ``shape`` without subsystem structure."""
    rows, cols = shape
    return ((rows,), (cols,))


def check_dims(dims: DimsTuple, shape: tuple[int, int]) -> DimsTuple:
    """Validate ``dims`` against a matrix ``shape`` and return it normalised."""
    if len(dims) != 2:
        raise ValueError("dims must be a pair (row_dims, col_dims)")
    rows = tuple(int(d) for d in dims[0])
    cols = tuple(int(d) for d in dims[1])
    if prod(rows) != shape[0] or prod(cols) != shape[1]:
        raise ValueError(f"dims {dims!r} incompatible with shape {shape!r}")
    return (rows, cols)


def tensor_dims(a: DimsTuple, b: DimsTuple) -> DimsTuple:
    """Dims of the tensor product of two objects."""
    rows = a[0] + b[0]
    cols = a[1] + b[1]
    # A ket tensored with a ket keeps a single trivial column dimension.
    if all(d == 1 for d in cols):
        cols = (1,)
    if all(d == 1 for d in rows):
        rows = (1,)
    return (rows, cols)
