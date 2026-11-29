r"""Time-dependent operators :math:`H(t) = H_0 + \sum_k f_k(t)\,H_k`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Union

from .operator import Operator

Coefficient = Callable[[float], complex]

__all__ = ["HamiltonianLike", "TimeDependentOperator", "as_time_dependent"]


class TimeDependentOperator:
    """Sum of operators with scalar time-dependent coefficients.

    Parameters
    ----------
    constant:
        Time-independent part ``H_0`` (may be ``None``).
    terms:
        Pairs ``(H_k, f_k)`` with ``f_k(t) -> complex``.

    Examples
    --------
    >>> import numpy as np, mesoq as mq
    >>> H = mq.TimeDependentOperator(mq.sigmaz(), [(mq.sigmax(), np.cos)])
    >>> H(0.0).allclose(mq.sigmaz() + mq.sigmax())
    True
    """

    __slots__ = ("constant", "terms")

    def __init__(
        self,
        constant: Operator | None = None,
        terms: Sequence[tuple[Operator, Coefficient]] = (),
    ) -> None:
        self.constant = constant
        self.terms: list[tuple[Operator, Coefficient]] = [(op, f) for op, f in terms]
        if constant is None and not self.terms:
            raise ValueError("empty time-dependent operator")
        for op, f in self.terms:
            if not callable(f):
                raise TypeError("time-dependent coefficients must be callables f(t)")
            if constant is not None and op.shape != constant.shape:
                raise ValueError("all terms must have the same shape")

    @property
    def reference(self) -> Operator:
        """An operator carrying the shape and dims of every term."""
        return self.constant if self.constant is not None else self.terms[0][0]

    @property
    def is_constant(self) -> bool:
        """``True`` if there is no time-dependent term."""
        return not self.terms

    def __call__(self, t: float) -> Operator:
        out = self.constant if self.constant is not None else 0 * self.terms[0][0]
        for op, f in self.terms:
            out = out + complex(f(t)) * op
        return out

    def __repr__(self) -> str:
        return f"TimeDependentOperator(shape={self.reference.shape}, n_terms={len(self.terms)})"


#: Accepted user formats: an :class:`Operator`, a :class:`TimeDependentOperator`
#: or a list ``[H0, (H1, f1), (H2, f2), ...]``.
HamiltonianLike = Union[Operator, TimeDependentOperator, Sequence[Any]]  # noqa: UP007


def as_time_dependent(H: HamiltonianLike) -> TimeDependentOperator:
    """Normalise the accepted Hamiltonian formats to :class:`TimeDependentOperator`."""
    if isinstance(H, TimeDependentOperator):
        return H
    if isinstance(H, Operator):
        return TimeDependentOperator(H)
    constant: Operator | None = None
    terms: list[tuple[Operator, Coefficient]] = []
    for item in H:
        if isinstance(item, Operator):
            constant = item if constant is None else constant + item
        elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], Operator):
            terms.append((item[0], item[1]))
        else:
            raise TypeError(f"unsupported Hamiltonian term: {item!r}")
    return TimeDependentOperator(constant, terms)
