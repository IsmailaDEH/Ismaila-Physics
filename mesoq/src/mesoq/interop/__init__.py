"""Optional conversions to and from QuTiP (``pip install mesoq[interop]``)."""

from __future__ import annotations

from typing import Any

from ..core.operator import Operator

__all__ = ["from_qutip", "to_qutip"]


def to_qutip(op: Operator) -> Any:
    """Convert an :class:`~mesoq.Operator` to a :class:`qutip.Qobj` (same dims)."""
    import qutip

    return qutip.Qobj(op.full(), dims=[list(op.dims[0]), list(op.dims[1])])


def from_qutip(q: Any) -> Operator:
    """Convert a :class:`qutip.Qobj` (operator, ket or bra) to an :class:`~mesoq.Operator`."""
    dims = q.dims
    return Operator(q.full(), (tuple(dims[0]), tuple(dims[1])))
