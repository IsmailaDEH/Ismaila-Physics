"""Shared type aliases."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

#: A dense complex array.
ComplexArray = npt.NDArray[np.complex128]
#: A dense real array.
RealArray = npt.NDArray[np.float64]
#: A 2-D matrix stored either densely or as CSR.
Matrix = npt.NDArray[np.complex128] | sp.csr_matrix
#: Time-dependent scalar coefficient ``f(t)``.
Coefficient = Callable[[float], complex]
#: Anything that :func:`numpy.asarray` turns into a float array.
ArrayLike = npt.ArrayLike
#: Scalar types accepted in arithmetic with operators.
Scalar = int | float | complex | np.number
SCALAR_TYPES = (int, float, complex, np.number)


def as_complex(x: object) -> complex:
    """``complex(x)`` for Python and NumPy scalars."""
    return complex(x)  # type: ignore[call-overload]


__all__ = [
    "SCALAR_TYPES",
    "ArrayLike",
    "Coefficient",
    "ComplexArray",
    "Matrix",
    "RealArray",
    "Scalar",
    "as_complex",
]
